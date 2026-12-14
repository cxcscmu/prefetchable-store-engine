#include "deepseek_v41.h"
#include <algorithm>
#include <cstring>
#include <fcntl.h>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace dm::deepseek_v41 {
Mapping::~Mapping() { if (data) munmap(data, bytes); }
bool Mapping::open(const std::string& path, size_t expected, std::string& err) {
  int fd = ::open(path.c_str(), O_RDONLY);
  struct stat st{};
  if (fd < 0 || fstat(fd, &st) || (size_t)st.st_size != expected) {
    if (fd >= 0) close(fd);
    err = "deepseek_v41: missing or incorrectly sized row table " + path;
    return false;
  }
  bytes = expected;
  data = mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
  close(fd);
  if (data == MAP_FAILED) { data = nullptr; err = "cannot mmap " + path; return false; }
  return true;
}
static std::vector<int> ints(std::string s) {
  std::replace(s.begin(), s.end(), ',', ' ');
  std::istringstream in(s);
  std::vector<int> v;
  for (int n; in >> n;) v.push_back(n);
  return v;
}
static float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }
static void rms(float* x, const float* w, int n, float eps) {
  float ss = 0;
  for (int i = 0; i < n; ++i) ss += x[i] * x[i];
  float r = 1.f / std::sqrt(ss / n + eps);
  for (int i = 0; i < n; ++i) x[i] = (x[i] * r) * (w ? w[i] : 1.f);
}
static float e4m3(uint8_t b) {
  const int e = (b >> 3) & 15, m = b & 7;
  float v = e ? std::ldexp(1.f + m / 8.f, e - 7) : std::ldexp(float(m), -9);
  return b & 128 ? -v : v;
}
static void rotate(float* x, int d, int rd, const std::vector<float>& inv, int p, bool inverse = false) {
  x += d - rd;
  for (int i = 0; i < rd / 2; ++i) {
    float a = p * inv[i] * (inverse ? -1.f : 1.f), c = std::cos(a), s = std::sin(a);
    float u = x[2*i], v = x[2*i+1];
    x[2*i] = u*c-v*s; x[2*i+1] = u*s+v*c;
  }
}
bool Flash::load(const LoadOpts& o, std::string& err) {
  if (!R.load(o.resident, o.res_mem, err)) return false;
  for (auto& kv : o.cfg) R.cfg[kv.first] = kv.second;
  try {
    auto num = [&](const char* k) { if (!R.has_cfg(k)) throw std::runtime_error(std::string("missing cfg ")+k); return int(R.geti(k)); };
    H=num("hidden"); NL=num("layers"); D=num("head_dim"); NH=num("n_heads"); QR=num("q_lora_rank");
    OG=num("o_groups"); OR=num("o_lora_rank"); RD=num("rope_head_dim"); window=num("window_size");
    IH=num("index_n_heads"); ID=num("index_head_dim"); topk=num("index_topk");
    candidate=num("candidate_source_layer"); blocks=num("candidate_topk_blocks"); block_size=num("candidate_block_size");
    ng=num("engram_max_ngram_size"); nh=num("engram_n_heads"); ed=num("engram_head_dim"); pad=num("engram_pad_id");
    eps=R.getf("norm_eps"); hc_eps=R.getf("hc_eps"); sinkhorn=num("hc_sinkhorn_iters");
    // the release's values (route_scale 1.5, swiglu_limit 10) unless the resident file states its own
    const float route_scale=R.has_cfg("route_scale")?float(R.getf("route_scale")):1.5f;
    const float swiglu_limit=R.has_cfg("swiglu_limit")?float(R.getf("swiglu_limit")):10.f;
    if (!(route_scale>0) || !(swiglu_limit>0)) throw std::runtime_error("invalid route_scale / swiglu_limit");
    mi.hidden=H; mi.layers=mi.steps=NL; mi.vocab=mi.vocab_out=num("vocab"); mi.experts=num("experts"); mi.top_k=num("topk");
    mi.shared_inter=num("inter"); mi.family="deepseek_v41"; mi.eos=num("eos"); mi.has_ref_path=true;
    if (H<=0 || NL<=0 || D<=0 || NH<=0 || QR<=0 || OG<=0 || OR<=0 || NH%OG || RD<0 || RD>D || RD%2 || window<=0 ||
        IH<=0 || ID<RD || topk<=0 || mi.vocab<=0 || mi.top_k<=0 || mi.top_k>mi.experts || num("hc_mult")!=4 || sinkhorn!=20 ||
        !(eps>0) || !(hc_eps>0) || ng<1 || pad<0 || pad>=mi.vocab)
      throw std::runtime_error("invalid dimensions, norms, or mHC configuration");
    ratios=ints(R.gets("compress_ratios"));
    auto sources=ints(R.gets("kv_source_layers")), indices=ints(R.gets("index_source_layers")), engrams=ints(R.gets("engram_layers"));
    if ((int)ratios.size()!=NL) throw std::runtime_error("compress_ratios must have one entry per layer");
    ExpertFormat f;
    if (!parse_expert_format("mxfp4_g32", H, mi.shared_inter, f, err)) return false;
    size_t rec=R.geti("record_bytes");
    if (rec<f.rec || rec%16384) throw std::runtime_error("invalid aligned MXFP4 record size");
    f.rec=rec; mi.formats={f}; mi.layer_fmt.assign(NL,0); mi.pool_share={1}; mi.layer_file=R.gets("layer_file");
    mi.layer_paths.clear();
    if (R.has_cfg("layer_paths")) {  // a profile's own record files (Manifest::apply_profile_experts), ';'-joined
      std::istringstream lp(R.gets("layer_paths"));
      for (std::string p; std::getline(lp,p,';');) mi.layer_paths.push_back(p);
      if ((int)mi.layer_paths.size()!=NL) throw std::runtime_error("layer_paths must name one file per layer");
    }
    mi.step_layer.resize(NL); std::iota(mi.step_layer.begin(),mi.step_layer.end(),0); mi.step_pass.assign(NL,-1);
    auto weight = [&](const std::string& n,int rows,int cols) {
      if (!R.has(n) && !R.has(n+".q")) throw std::runtime_error("missing matrix "+n);
      Weight w=R.weight(n);
      if (w.rows!=rows || w.cols!=cols) throw std::runtime_error("matrix shape mismatch: "+n);
      return w;
    };
    auto vec = [&](const std::string& n,int count) {
      if (!R.has(n) || R.info(n).dtype!="f32" || R.info(n).nbytes!=size_t(count)*4) throw std::runtime_error("missing/invalid f32 tensor "+n);
      return R.f32(n);
    };
    auto i64 = [&](const std::string& n,int count) {
      if (!R.has(n) || R.info(n).dtype!="i64" || R.info(n).nbytes!=size_t(count)*8) throw std::runtime_error("missing/invalid hash tensor "+n);
      return static_cast<const int64_t*>(R.ptr(n));
    };
    head=weight("head.weight",mi.vocab,H); norm=vec("norm.weight",H);
    if (!engrams.empty()) {
      if (ng<2 || nh<=0 || ed<=0 || ed%32) throw std::runtime_error("invalid Engram dimensions");
      token_map=i64("engram.token_map",mi.vocab);
      for (int i=0;i<mi.vocab;++i) if (token_map[i]<0) throw std::runtime_error("negative compressed token id");
    }
    layers.resize(NL); views.resize(NL);
    int source=-1, index=-1;
    for (int l=0;l<NL;++l) {
      auto& w=layers[l]; std::string p="layers."+std::to_string(l)+".";
      for (int j=0;j<2;++j) {
        std::string h=p+(j?"hc_ffn":"hc_attn");
        w.hc[j]=weight(h+"_fn",24,4*H); w.base[j]=vec(h+"_base",24); w.scale[j]=vec(h+"_scale",3);
        w.norm[j]=vec(p+(j?"ffn_norm.weight":"attn_norm.weight"),H);
      }
      w.qa=weight(p+"attn.wq_a.weight",QR,H); w.qb=weight(p+"attn.wq_b.weight",NH*D,QR);
      w.kv=weight(p+"attn.wkv.weight",D,H); w.oa=weight(p+"attn.wo_a.weight",OG*OR,NH*D/OG); w.ob=weight(p+"attn.wo_b.weight",H,OG*OR);
      w.qn=vec(p+"attn.q_norm.weight",QR); w.kn=vec(p+"attn.kv_norm.weight",D); w.sink=vec(p+"attn.attn_sink",NH);
      w.router=weight(p+"ffn.gate.weight",mi.experts,H); w.bias=vec(p+"ffn.gate.bias",mi.experts);
      w.sg=weight(p+"ffn.shared_experts.w1.weight",mi.shared_inter,H);
      w.su=weight(p+"ffn.shared_experts.w3.weight",mi.shared_inter,H);
      w.sd=weight(p+"ffn.shared_experts.w2.weight",H,mi.shared_inter);
      auto& v=views[l]; v.router=&w.router; v.router_bias=w.bias;
      v.rule=MoeView::SQRTSOFTPLUS_BIAS_TOPK_SCALED; v.route_scale=route_scale;
      v.act=MoeView::CLAMPED_SWIGLU; v.gate_cap=v.up_cap=swiglu_limit;
      v.shared=true; v.sh_gate=&w.sg; v.sh_up=&w.su; v.sh_down=&w.sd; v.sh_scalar_gate=nullptr;
      w.ratio=ratios[l];
      if (std::find(sources.begin(),sources.end(),l)!=sources.end()) {
        source=l; w.ckv=weight(p+"attn.compressor.wkv.weight",D,H);
        w.cn=vec(p+"attn.compressor.norm.weight",D);
        if (w.ratio>1) w.cgate=weight(p+"attn.compressor.wgate.weight",D,H);
      }
      if (std::find(indices.begin(),indices.end(),l)!=indices.end()) {
        index=l; w.iq=weight(p+"attn.indexer.wq_b.weight",IH*ID,QR); w.iw=weight(p+"attn.indexer.weights_proj.weight",IH,H);
        if (source==l) { w.ik=weight(p+"attn.indexer.wk.weight",ID,D); w.ikn=vec(p+"attn.indexer.k_norm.weight",ID); }
      }
      w.source=source; w.index_source=index;
      if (w.ratio<0 || (w.ratio && (source<0 || index<source || ratios[source]!=w.ratio)) || (source==l && (index!=l || !w.ratio)))
        throw std::runtime_error("invalid shared KV/index source layout");
      if (std::find(engrams.begin(),engrams.end(),l)!=engrams.end()) {
        const std::string e=p+"engram.";
        w.ekv=weight(e+"wkv.weight",5*H,(ng-1)*nh*ed); w.eq=vec(e+"q_weight",4*H); w.ek=vec(e+"k_weight",4*H);
        w.mult=i64(e+"multipliers",ng); w.primes=i64(e+"primes",(ng-1)*nh); w.offsets=i64(e+"offsets",(ng-1)*nh);
        w.rows=R.geti(e+"rows"); w.weight_scale=R.getf(e+"weight_scale");
        for (int j=0;j<(ng-1)*nh;++j) if (w.primes[j]<=0 || w.offsets[j]<0 || w.offsets[j]+w.primes[j]>w.rows) throw std::runtime_error("Engram hash outside table");
        w.table=std::make_unique<Mapping>();
        if (!w.table->open(o.dir+"/"+R.gets(e+"file"),w.rows*ed,err)) return false;
        if (R.has_cfg(e+"scales_file")) {
          w.table_scales=std::make_unique<Mapping>();
          if (!w.table_scales->open(o.dir+"/"+R.gets(e+"scales_file"),w.rows*(ed/32),err)) return false;
        }
      }
    }
    inv.resize(RD/2); cinv.resize(RD/2);
    double theta=R.getf("rope_theta"), ctheta=R.getf("compress_rope_theta");
    int original=num("original_seq_len"); double factor=R.getf("rope_factor");
    if (!(theta>0) || !(ctheta>0) || !(factor>0)) throw std::runtime_error("invalid RoPE configuration");
    for (int j=0;j<RD/2;++j) {
      inv[j]=std::pow(theta,-2.0*j/RD); cinv[j]=std::pow(ctheta,-2.0*j/RD);
      if (original>0) {
        auto corr=[&](double b) { return RD*std::log(original/(b*2*3.141592653589793))/(2*std::log(ctheta)); };
        double low=std::max(0.,std::floor(corr(R.getf("beta_fast")))), high=std::min(double(RD-1),std::ceil(corr(R.getf("beta_slow"))));
        double ramp=std::clamp((j-low)/std::max(high-low,1e-3),0.,1.);
        cinv[j]*=(1-ramp)+ramp/factor;
      }
    }
    stride=size_t(NL)*(4*D+ID);
    return embeddings.open(o.dir+"/"+R.gets("emb_file"),R.geti("emb_off"),H,err);
  } catch (const std::exception& ex) { err=std::string("deepseek_v41: ")+ex.what(); return false; }
}
bool Flash::bind(Core& c,std::string&) {
  core=&c; ref=c.o.ref;
  xb.init(std::max({4*H,NH*D,QR,OG*OR,(ng-1)*nh*ed,IH*ID}),c.o.prec);
  emb.resize(H); output.resize(mi.vocab); c.views.resize(NL);
  for (int l=0;l<NL;++l) c.views[l]=&views[l];
  return true;
}
std::unique_ptr<State> Flash::new_state(int ctx,std::string& err) {
  if (ctx<=0 || size_t(ctx)>SIZE_MAX/pos_bytes()) { err="invalid DeepSeek context size"; return nullptr; }
  auto s=std::make_unique<Sequence>(); s->ctx=ctx;
  try { s->cache.resize(size_t(ctx)*stride); s->history.resize(ng-1); }
  catch (const std::bad_alloc&) { err="cannot allocate DeepSeek KV cache"; return nullptr; }
  reset(*s); return s;
}
void Flash::reset(State& st) { auto& s=static_cast<Sequence&>(st); s.pos=0; std::fill(s.cache.begin(),s.cache.end(),0); std::fill(s.history.begin(),s.history.end(),token_map?token_map[pad]:pad); }
size_t Flash::fixed_bytes(const State&) const { return size_t(ng-1)*sizeof(int64_t); }
bool Flash::save_fixed(const State& st,void* dst) const { auto& s=static_cast<const Sequence&>(st); if (fixed_bytes(st)) std::memcpy(dst,s.history.data(),fixed_bytes(st)); return true; }
bool Flash::load_fixed(State& st,const void* src,int pos) { auto& s=static_cast<Sequence&>(st); if (pos<0||pos>s.ctx) return false; if (fixed_bytes(st)) std::memcpy(s.history.data(),src,fixed_bytes(st)); s.pos=pos; return true; }
bool Flash::save_pos(const State& st,int p0,int p1,void* dst) const { auto& s=static_cast<const Sequence&>(st); if(p0<0||p1<p0||p1>s.pos) return false; std::memcpy(dst,s.cache.data()+size_t(p0)*stride,(p1-p0)*pos_bytes()); return true; }
bool Flash::load_pos(State& st,int p0,int p1,const void* src) { auto& s=static_cast<Sequence&>(st); if(p0<0||p1<p0||p1>s.ctx) return false; std::memcpy(s.cache.data()+size_t(p0)*stride,src,(p1-p0)*pos_bytes()); return true; }
ModelMem Flash::mem(const State& st) const { auto& s=static_cast<const Sequence&>(st); ModelMem m; m.resident=R.size; m.kv_reserved=s.cache.size()*4; m.recurrent=fixed_bytes(st); return m; }
void Flash::product(const Weight& w,const float* x,float* y) { if(w.quantised()) xb.prep(x,w.cols); mv(w,0,w.rows,w.quantised()?&xb.q:nullptr,x,y,ref); core->t.bytes_res+=w.bytes(); }
void Flash::hc_mixes(const Layer& w,int j,const std::vector<float>& h,float* pre,float* post,float* comb) {
  float z[24], ss=0; product(w.hc[j],h.data(),z);
  for(float x:h) ss+=x*x;
  float r=1/std::sqrt(ss/h.size()+eps);
  for(int a=0;a<4;++a) { pre[a]=sigmoid(z[a]*r*w.scale[j][0]+w.base[j][a])+hc_eps; post[a]=2*sigmoid(z[a+4]*r*w.scale[j][1]+w.base[j][a+4]); }
  for(int a=0;a<4;++a) {
    float mx=-INFINITY,sum=0;
    for(int b=0;b<4;++b) { int i=4*a+b; comb[i]=z[8+i]*r*w.scale[j][2]+w.base[j][8+i]; mx=std::max(mx,comb[i]); }
    for(int b=0;b<4;++b) sum+=(comb[4*a+b]=std::exp(comb[4*a+b]-mx));
    for(int b=0;b<4;++b) comb[4*a+b]=comb[4*a+b]/sum+hc_eps;
  }
  for(int it=0;it<sinkhorn;++it) {
    if(it) for(int a=0;a<4;++a) { float sum=hc_eps; for(int b=0;b<4;++b) sum+=comb[4*a+b]; for(int b=0;b<4;++b) comb[4*a+b]/=sum; }
    for(int b=0;b<4;++b) { float sum=hc_eps; for(int a=0;a<4;++a) sum+=comb[4*a+b]; for(int a=0;a<4;++a) comb[4*a+b]/=sum; }
  }
}
void Flash::hc_pre(const std::vector<float>& h,const float* pre,std::vector<float>& x) { std::fill(x.begin(),x.end(),0); for(int a=0;a<4;++a) for(int i=0;i<H;++i) x[i]+=pre[a]*h[a*H+i]; }
void Flash::hc_post(std::vector<float>& h,const std::vector<float>& x,const float* post,const float* comb) {
  std::vector<float> next(4*H);
  for(int b=0;b<4;++b) for(int i=0;i<H;++i) { float v=0; for(int a=0;a<4;++a) v+=comb[a*4+b]*h[a*H+i]; next[b*H+i]=post[b]*x[i]+v; }
  h.swap(next);
}
void Flash::engram(Sequence& s,int l,int tok,std::vector<float>& h) {
  const auto& w=layers[l]; if(!w.table) return;
  std::vector<float> rows((ng-1)*nh*ed), kv(5*H);
  uint64_t hash=uint64_t(token_map[tok])*uint64_t(w.mult[0]);
  for(int n=1;n<ng;++n) {
    hash^=uint64_t(s.history[n-1])*uint64_t(w.mult[n]);
    for(int a=0;a<nh;++a) {
      int col=(n-1)*nh+a; int64_t row=hash%uint64_t(w.primes[col])+w.offsets[col];
      auto* data=static_cast<const uint8_t*>(w.table->data)+row*ed;
      auto* scales=w.table_scales?static_cast<const uint8_t*>(w.table_scales->data)+row*(ed/32):nullptr;
      for(int j=0;j<ed;++j) rows[col*ed+j]=e4m3(data[j])*(scales?std::ldexp(1.f,int(scales[j/32])-127):w.weight_scale);
    }
  }
  product(w.ekv,rows.data(),kv.data());
  for(int a=0;a<4;++a) {
    float hs=0,ks=0,dot=0;
    for(int i=0;i<H;++i) { int j=a*H+i; hs+=h[j]*h[j]; ks+=kv[j]*kv[j]; dot+=h[j]*(w.eq[j]*w.ek[j])*kv[j]; }
    dot*=1/std::sqrt(hs/H+eps)/std::sqrt(ks/H+eps)/std::sqrt(float(H));
    float gate=sigmoid(std::copysign(std::sqrt(std::max(std::abs(dot),1e-6f)),dot));
    for(int i=0;i<H;++i) h[a*H+i]+=gate*kv[4*H+i];
  }
}
void Flash::attention(Sequence& s,int l,const std::vector<float>& x,std::vector<float>& y,std::vector<int>& selected,std::vector<int>& candidates) {
  auto& w=layers[l]; int p=s.pos;
  auto at=[&](int layer,int pos,int off) { return s.cache.data()+size_t(pos)*stride+size_t(layer)*(4*D+ID)+off; };
  const auto& freq=w.ratio?cinv:inv;
  std::vector<float> qr(QR),q(NH*D),o(NH*D),low(OG*OR);
  product(w.qa,x.data(),qr.data()); rms(qr.data(),w.qn,QR,eps); product(w.qb,qr.data(),q.data());
  for(int a=0;a<NH;++a) rotate(q.data()+a*D,D,RD,freq,p);
  float* kv=at(l,p,0); product(w.kv,x.data(),kv); rms(kv,w.kn,D,eps); rotate(kv,D,RD,freq,p);
  if(w.ratio && w.source==l) {
    product(w.ckv,x.data(),at(l,p,D));
    if(w.ratio>1) product(w.cgate,x.data(),at(l,p,2*D));
    if((p+1)%w.ratio==0) {
      float* c=at(l,p,3*D);
      for(int j=0;j<D;++j) {
        float mx=-INFINITY,sum=0,val=0;
        for(int t=p+1-w.ratio;t<=p;++t) mx=std::max(mx,at(l,t,2*D)[j]);
        for(int t=p+1-w.ratio;t<=p;++t) { float z=std::exp(at(l,t,2*D)[j]-mx); sum+=z; val+=z*at(l,t,D)[j]; }
        c[j]=val/sum;
      }
      rms(c,w.cn,D,eps); product(w.ik,c,at(l,p,4*D)); rms(at(l,p,4*D),w.ikn,ID,eps);
      rotate(at(l,p,4*D),ID,RD,freq,p+1-w.ratio); rotate(c,D,RD,freq,p+1-w.ratio);
    }
  }
  if(w.ratio && w.index_source==l) {
    int n=(p+1)/w.ratio;
    std::vector<float> iq(IH*ID),iw(IH),scores(n,0);
    product(w.iq,qr.data(),iq.data()); product(w.iw,x.data(),iw.data());
    for(int a=0;a<IH;++a) rotate(iq.data()+a*ID,ID,RD,freq,p);
    for(int t=0;t<n;++t) for(int a=0;a<IH;++a) {
      float dot=0; const float* k=at(w.source,(t+1)*w.ratio-1,4*D);
      for(int j=0;j<ID;++j) dot+=iq[a*ID+j]*k[j];
      scores[t]+=std::max(dot,0.f)*iw[a]/std::sqrt(float(ID*IH));
    }
    if(l==candidate && n) {
      int nb=(n+block_size-1)/block_size; std::vector<float> bs(nb,-INFINITY); std::vector<int> order(nb);
      for(int t=0;t<n;++t) bs[t/block_size]=std::max(bs[t/block_size],scores[t]); bs.back()=INFINITY;
      std::iota(order.begin(),order.end(),0); std::stable_sort(order.begin(),order.end(),[&](int a,int b){return bs[a]>bs[b];});
      candidates.assign(nb,0); for(int j=0;j<std::min(blocks,nb);++j) candidates[order[j]]=1;
    }
    selected.clear(); for(int t=0;t<n;++t) if(candidate<0 || l<=candidate || (t/block_size<(int)candidates.size() && candidates[t/block_size])) selected.push_back(t);
    std::stable_sort(selected.begin(),selected.end(),[&](int a,int b){return scores[a]>scores[b];});
    if((int)selected.size()>topk) selected.resize(topk); std::sort(selected.begin(),selected.end());
  }
  std::vector<const float*> keys;
  for(int t=std::max(0,p-window+1);t<=p;++t) keys.push_back(at(l,t,0));
  if(w.ratio) for(int t:selected) keys.push_back(at(w.source,(t+1)*w.ratio-1,3*D));
  for(int a=0;a<NH;++a) {
    std::vector<float> scores(keys.size()); float mx=w.sink[a];
    for(size_t t=0;t<keys.size();++t) { float dot=0; for(int j=0;j<D;++j) dot+=q[a*D+j]*keys[t][j]; scores[t]=dot/std::sqrt(float(D)); mx=std::max(mx,scores[t]); }
    float sum=std::exp(w.sink[a]-mx);
    for(float& v:scores) { v=std::exp(v-mx); sum+=v; }
    for(size_t t=0;t<keys.size();++t) for(int j=0;j<D;++j) o[a*D+j]+=(scores[t]/sum)*keys[t][j];
    rotate(o.data()+a*D,D,RD,freq,p,true);
  }
  // wo_a has independent input slices per group, not one dense projection.
  int width=NH*D/OG;
  for(int g=0;g<OG;++g) {
    const float* input=o.data()+g*width;
    if(w.oa.quantised()) xb.prep(input,width);
    mv(w.oa,g*OR,(g+1)*OR,w.oa.quantised()?&xb.q:nullptr,input,low.data()+g*OR,ref);
  }
  product(w.ob,low.data(),y.data());
}
void Flash::step(State& st,int32_t tok,Want want) {
  auto& s=static_cast<Sequence&>(st);
  if(s.pos>=s.ctx || tok<0 || tok>=mi.vocab) throw std::out_of_range("DeepSeek token/context outside bounds");
  embeddings.row(tok,emb.data()); core->token_start(s.pos,tok,emb.data());
  std::vector<float> h(4*H),x(H),y(H); for(int a=0;a<4;++a) std::copy(emb.begin(),emb.end(),h.begin()+a*H);
  float pre[4]={.25f,.25f,.25f,.25f},next[4],post[4],comb[16]; std::vector<int> selected,candidates;
  for(int l=0;l<NL;++l) {
    engram(s,l,tok,h);
    for(int j=0;j<2;++j) {
      hc_mixes(layers[l],j,h,next,post,comb); hc_pre(h,pre,x); rms(x.data(),layers[l].norm[j],H,eps);
      if(j) core->moe_step(l,x.data(),y.data(),views[l]); else attention(s,l,x,y,selected,candidates);
      hc_post(h,y,post,comb); std::copy(next,next+4,pre);
    }
  }
  if(want!=Want::NONE) { hc_pre(h,pre,x); rms(x.data(),norm,H,eps); product(head,x.data(),output.data()); }
  for(int j=ng-2;j>0;--j) s.history[j]=s.history[j-1];
  if(ng>1) s.history[0]=token_map?token_map[tok]:tok;
  ++s.pos; core->token_end();
}
}  // namespace dm::deepseek_v41

namespace dm {
std::unique_ptr<Model> make_deepseek_v41() { return std::make_unique<deepseek_v41::Flash>(); }
}
