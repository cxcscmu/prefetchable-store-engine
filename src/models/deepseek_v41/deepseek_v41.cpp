#include "deepseek_v41.h"
#include "../../core/gpu_gemm.h"
#include "../../core/gpu_half.h"
#include "dmeng/pool.h"
#include "dmeng/routing_policy.h"
#include <algorithm>
#include <chrono>
#include <cmath>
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
// zero-filled pages, reserved only: a page becomes resident when a position first writes it
bool Mapping::anon(size_t n, std::string& err) {
  if (data) { munmap(data, bytes); data = nullptr; bytes = 0; }
  if (!n) { err = "empty region"; return false; }
  void* p = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
  if (p == MAP_FAILED) { err = "cannot reserve " + std::to_string(n) + " bytes"; return false; }
  data = p; bytes = n;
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
// (the per-position functions below are out of line: under -ffp-contract=fast an inlined copy could fuse its products
// with its caller's adds differently, so the single step and the chunk pass call one compiled body each)
#define DS_NOINLINE __attribute__((noinline))
DS_NOINLINE static void rms(float* x, const float* w, int n, float eps) {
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
// cos / sin of position p's angles (sign -1: the inverse rotation), the same float expressions as a per-call rotation
static void angles(const std::vector<float>& inv, int p, float sign, float* cs, float* sn) {
  for (size_t i = 0; i < inv.size(); ++i) { float a = p * inv[i] * sign; cs[i] = std::cos(a); sn[i] = std::sin(a); }
}
static void rotate(float* x, int d, int rd, const float* cs, const float* sn) {
  x += d - rd;
  for (int i = 0; i < rd / 2; ++i) {
    float c = cs[i], s = sn[i];
    float u = x[2*i], v = x[2*i+1];
    x[2*i] = u*c-v*s; x[2*i+1] = u*s+v*c;
  }
}
// q . k: the reference path's serial order on float keys; eight independent lanes on the fp16 cache (vectorised)
static inline float dotk(const float* q, const float* k, int n) {
  float d = 0;
  for (int j = 0; j < n; ++j) d += q[j] * k[j];
  return d;
}
static inline float dotk(const float* q, const _Float16* k, int n) {
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  int j = 0;
  for (; j + 8 <= n; j += 8)
    for (int u = 0; u < 8; ++u) acc[u] += q[j+u] * float(k[j+u]);
  float d = ((acc[0]+acc[1])+(acc[2]+acc[3]))+((acc[4]+acc[5])+(acc[6]+acc[7]));
  for (; j < n; ++j) d += q[j] * float(k[j]);
  return d;
}
template <class T> static inline void put(T* d, const float* s, int n) { for (int i = 0; i < n; ++i) d[i] = T(s[i]); }

bool Flash::load(const LoadOpts& lo, std::string& err) {
  if (!R.load(lo.resident, lo.res_mem, err)) return false;
  res_mem = lo.res_mem;
  for (auto& kv : lo.cfg) R.cfg[kv.first] = kv.second;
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
    mi.has_verify=true;  // the multi-position verify pass (the chunk pass with the rollback of pos and the Engram history)
    if (H<=0 || NL<=0 || D<=0 || NH<=0 || QR<=0 || OG<=0 || OR<=0 || NH%OG || RD<0 || RD>D || RD%2 || window<=0 ||
        IH<=0 || ID<RD || topk<=0 || mi.vocab<=0 || mi.top_k<=0 || mi.top_k>mi.experts || num("hc_mult")!=4 || sinkhorn!=20 ||
        !(eps>0) || !(hc_eps>0) || ng<1 || pad<0 || pad>=mi.vocab || (candidate>=0 && block_size<=0))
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
        std::string hp=p+(j?"hc_ffn":"hc_attn");
        w.hc[j]=weight(hp+"_fn",24,4*H); w.base[j]=vec(hp+"_base",24); w.scale[j]=vec(hp+"_scale",3);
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
        if (!w.table->open(lo.dir+"/"+R.gets(e+"file"),w.rows*ed,err)) return false;
        if (R.has_cfg(e+"scales_file")) {
          w.table_scales=std::make_unique<Mapping>();
          if (!w.table_scales->open(lo.dir+"/"+R.gets(e+"scales_file"),w.rows*(ed/32),err)) return false;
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
        double lo_=std::max(0.,std::floor(corr(R.getf("beta_fast")))), high=std::min(double(RD-1),std::ceil(corr(R.getf("beta_slow"))));
        double ramp=std::clamp((j-lo_)/std::max(high-lo_,1e-3),0.,1.);
        cinv[j]*=(1-ramp)+ramp/factor;
      }
    }
    // the compact per-position layout: every layer's KV, and the compressor / index-key slots of the KV source layers
    // only (the layers that write them; every other layer reads its source's). ratio 1 pools a single position
    // (softmax weight exactly 1), so it keeps neither the raw compressor row nor the gate.
    size_t off=0;
    for (int l=0;l<NL;++l) {
      auto& w=layers[l];
      w.o_kv=off; off+=D;
      if (w.ratio && w.source==l) {
        if (w.ratio>1) { w.o_ckv=off; off+=D; w.o_gate=off; off+=D; }
        w.o_c=off; off+=D; w.o_ik=off; off+=ID;
      }
    }
    stride=off;
    if (!embeddings.open(lo.dir+"/"+R.gets("emb_file"),R.geti("emb_off"),H,err)) return false;
    return prefill_declared(lo.prefill,po,err);  // the prompt path's values the manifest declares (else the defaults)
  } catch (const std::exception& ex) { err=std::string("deepseek_v41: ")+ex.what(); return false; }
}
bool Flash::bind(Core& c,std::string& err) {
  core=&c; ref=c.o.ref; f16=!ref; prec=c.o.prec;
  xb.init(std::max({4*H,H,NH*D,QR,D,OG*OR,(ng-1)*nh*ed}),c.o.prec);
  xo.clear(); xo.resize(OG);
  for (auto& x : xo) x.init(NH*D/OG,c.o.prec);
  emb.assign(H,0); output.assign(mi.vocab,0); c.views.resize(NL);
  for (int l=0;l<NL;++l) c.views[l]=&views[l];
  h.assign(4*H,0); hn.assign(4*H,0); xv.assign(H,0); yv.assign(H,0);
  qr.assign(QR,0); q.assign(NH*D,0); o.assign(NH*D,0); low.assign(OG*OR,0);
  kvf.assign(D,0); ckvf.assign(D,0); gatef.assign(D,0); cf.assign(D,0); ikf.assign(ID,0);
  iqv.assign(IH*ID,0); iwv.assign(IH,0);
  att.assign(size_t(NH)*(window+topk),0); keys.assign(window+topk,nullptr);
  erows.assign(std::max(0,(ng-1)*nh*ed),0); ekvv.assign(5*H,0);
  rope.assign(4*(RD/2),0); ropei.assign(4*(RD/2),0); ropec.assign(2*(RD/2),0);
  for (int b=0;b<256;++b) e4m3_lut[b]=e4m3(uint8_t(b));
  return true;
}
std::unique_ptr<State> Flash::new_state(int ctx,std::string& err) {
  const size_t pb=pos_bytes();
  if (ctx<=0 || !pb || size_t(ctx)>SIZE_MAX/pb) { err="invalid DeepSeek context size"; return nullptr; }
  auto s=std::make_unique<Sequence>(); s->ctx=ctx; s->f16=f16;
  std::string e2;
  if (!s->cache.anon(size_t(ctx)*pb,e2)) { err="cannot allocate DeepSeek KV cache: "+e2; return nullptr; }
  try {
    s->history.resize(ng-1);
    // default-initialised (untouched until the indexer writes them)
    s->iscore.reset(new float[size_t(ctx)+1]); s->bscore.reset(new float[size_t(ctx)+1]);
    s->sel.reset(new int[size_t(ctx)+1]); s->order.reset(new int[size_t(ctx)+1]); s->cand.reset(new uint8_t[size_t(ctx)+1]);
    s->blk.assign(std::max(1,blocks),0);
  } catch (const std::bad_alloc&) { err="cannot allocate DeepSeek indexer scratch"; return nullptr; }
  s->cur.sel=s->sel.get(); s->cur.blk=s->blk.data();
  reset(*s); return s;
}
// No clear of the cache: step() writes every slot of a position before anything reads it, and nothing reads a position
// at or past s.pos, so a reset state computes and saves exactly what a fresh one does.
void Flash::reset(State& st) {
  auto& s=static_cast<Sequence&>(st); s.pos=0; s.cur.nsel=s.cur.ncand=s.cur.nblk=0; s.cand_of=nullptr;
  std::fill(s.history.begin(),s.history.end(),token_map?token_map[pad]:pad);
  ver.live=false; greedy_=-1;
}
size_t Flash::fixed_bytes(const State&) const { return size_t(ng-1)*sizeof(int64_t); }
bool Flash::save_fixed(const State& st,void* dst) const { auto& s=static_cast<const Sequence&>(st); if (fixed_bytes(st)) std::memcpy(dst,s.history.data(),fixed_bytes(st)); return true; }
bool Flash::load_fixed(State& st,const void* src,int pos) {
  auto& s=static_cast<Sequence&>(st); if (pos<0||pos>s.ctx) return false;
  if (fixed_bytes(st)) std::memcpy(s.history.data(),src,fixed_bytes(st));
  s.pos=pos; s.cand_of=nullptr; ver.live=false; return true;
}
bool Flash::save_pos(const State& st,int p0,int p1,void* dst) const {
  auto& s=static_cast<const Sequence&>(st);
  if (s.f16!=f16 || p0<0 || p1<p0 || p1>s.pos) return false;
  const size_t pb=pos_bytes();
  std::memcpy(dst,static_cast<const char*>(s.cache.data)+size_t(p0)*pb,size_t(p1-p0)*pb); return true;
}
bool Flash::load_pos(State& st,int p0,int p1,const void* src) {
  auto& s=static_cast<Sequence&>(st);
  if (s.f16!=f16 || p0<0 || p1<p0 || p1>s.ctx) return false;
  const size_t pb=pos_bytes();
  std::memcpy(static_cast<char*>(s.cache.data)+size_t(p0)*pb,src,size_t(p1-p0)*pb); return true;
}
ModelMem Flash::mem(const State& st) const {
  auto& s=static_cast<const Sequence&>(st); ModelMem m; m.resident=R.size; m.kv_reserved=s.cache.bytes; m.recurrent=fixed_bytes(st);
  m.prefill_scratch=span_bytes(); return m;
}

// n matrices over one input x (K values) in one fork-join on the core's pool. Each row is mv's, computed by one thread
// start to finish: the same bits as the serial products, whatever the thread count. Quantised inputs are prepared
// inside the fork-join (run_rows_q) when K is whole activation blocks, else once before it.
GpuHalf* Flash::dec_gpu(int n) {
  (void)n;
  if (ref || gpu_decode == 0) return nullptr;
  if (!GpuDecodeStats::gpu_decode_pick(gpu_decode, core->ns.on, H)) return nullptr;
  if (!gpu.half() && !gpu_dec_tried) {
    gpu_dec_tried = true;
    bool handled = false;
    gpu_stats.gpu_setup_error.clear();
    prefill_option("prefill_fast", "1", po, gpu, R.base, R.size, core, handled, gpu_stats.gpu_setup_error);
  }
  GpuHalf* gh = gpu.half();
  return (gh && gh->dec_ready()) ? gh : nullptr;
}

void Flash::rows(const Job* jb,int n,int chunk,const float* x,int K) {
  if (step_gh && n <= 16) {
    GpuHalf::DecMatJob dj[16];
    uint8_t done[16]{};
    for (int i = 0; i < n; i++) dj[i] = {jb[i].w, jb[i].w->rows, &jb[i].xf, &jb[i].out};
    if (step_gh->dec_mats_run(1, dj, n, done)) return;
    Job rem[16];
    int nr = 0;
    for (int i = 0; i < n; i++)
      if (!done[i]) rem[nr++] = jb[i];
    if (nr == 0) return;
    bool qz = false;
    for (int i = 0; i < nr; ++i) qz |= rem[i].w->quantised();
    double* bytes = &core->t.bytes_res;
    if (qz && K % XB == 0) {
      XBuf* qs[1] = {&xb};
      const float* xs[1] = {x};
      const int ks[1] = {K};
      run_rows_q(*core->pool, rem, nr, chunk, ref, bytes, qs, xs, ks, 1);
      return;
    }
    if (qz) xb.prep(x, K);
    run_rows(*core->pool, rem, nr, chunk, ref, bytes);
    return;
  }
  bool qz=false;
  for (int i=0;i<n;++i) qz|=jb[i].w->quantised();
  double* bytes=&core->t.bytes_res;
  if (qz && K%XB==0) {
    XBuf* qs[1]={&xb}; const float* xs[1]={x}; const int ks[1]={K};
    run_rows_q(*core->pool,jb,n,chunk,ref,bytes,qs,xs,ks,1);
    return;
  }
  if (qz) xb.prep(x,K);
  run_rows(*core->pool,jb,n,chunk,ref,bytes);
}
void Flash::product(const Weight& w,const float* x,float* y,int chunk) { Job j{&w,&xb.q,x,y}; rows(&j,1,chunk,x,w.cols); }

// ------------------------------------------------------------------------------------------- per-position arithmetic
// the mHC mixes of block j from its projection z [24] of the streams hh [4H]: pre (the next block's), post, comb
DS_NOINLINE void Flash::hc_finish(const Layer& w,int j,const float* hh,const float* z,float* pre,float* post,float* comb) const {
  float ss=0;
  for(int i=0;i<4*H;++i) ss+=hh[i]*hh[i];
  float r=1/std::sqrt(ss/float(4*H)+eps);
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
DS_NOINLINE void Flash::hc_pre(const float* hh,const float* pre,float* x) const {
  std::fill(x,x+H,0.f); for(int a=0;a<4;++a) for(int i=0;i<H;++i) x[i]+=pre[a]*hh[a*H+i];
}
DS_NOINLINE void Flash::hc_post(const float* hh,const float* x,const float* post,const float* comb,float* out) const {
  for(int b=0;b<4;++b) for(int i=0;i<H;++i) { float v=0; for(int a=0;a<4;++a) v+=comb[a*4+b]*hh[a*H+i]; out[b*H+i]=post[b]*x[i]+v; }
}
// the Engram rows of token tok after the history hist [ng - 1] (the compressed ids before it, newest first)
DS_NOINLINE void Flash::engram_rows(const Layer& w,int tok,const int64_t* hist,float* rowsb) const {
  uint64_t hash=uint64_t(token_map[tok])*uint64_t(w.mult[0]);
  for(int n=1;n<ng;++n) {
    hash^=uint64_t(hist[n-1])*uint64_t(w.mult[n]);
    for(int a=0;a<nh;++a) {
      int col=(n-1)*nh+a; int64_t row=hash%uint64_t(w.primes[col])+w.offsets[col];
      auto* data=static_cast<const uint8_t*>(w.table->data)+row*ed;
      float* dst=rowsb+size_t(col)*ed;
      if(w.table_scales) {
        auto* scales=static_cast<const uint8_t*>(w.table_scales->data)+row*(ed/32);
        for(int b=0;b<ed/32;++b) { const float sc=std::ldexp(1.f,int(scales[b])-127); for(int j=32*b;j<32*b+32;++j) dst[j]=e4m3_lut[data[j]]*sc; }
      } else {
        for(int j=0;j<ed;++j) dst[j]=e4m3_lut[data[j]]*w.weight_scale;
      }
    }
  }
}
// the gated Engram value into the streams hh [4H] from its projection kv [5H]
DS_NOINLINE void Flash::engram_gate(const Layer& w,float* hh,const float* kv) const {
  for(int a=0;a<4;++a) {
    float hs=0,ks=0,dot=0;
    for(int i=0;i<H;++i) { int j=a*H+i; hs+=hh[j]*hh[j]; ks+=kv[j]*kv[j]; dot+=hh[j]*(w.eq[j]*w.ek[j])*kv[j]; }
    dot*=1/std::sqrt(hs/H+eps)/std::sqrt(ks/H+eps)/std::sqrt(float(H));
    float gate=sigmoid(std::copysign(std::sqrt(std::max(std::abs(dot),1e-6f)),dot));
    for(int i=0;i<H;++i) hh[a*H+i]+=gate*kv[4*H+i];
  }
}
// position p's rotations, both frequency tables (inv, cinv), forward (rp) and inverse (rpi): [2 tables][cos, sin][RD/2]
DS_NOINLINE void Flash::rope_at(int p,float* rp,float* rpi) const {
  const int half=RD/2;
  for(int fi=0;fi<2;++fi) {
    const auto& fr=fi?cinv:inv;
    angles(fr,p,1.f,rp+2*fi*half,rp+(2*fi+1)*half);
    angles(fr,p,-1.f,rpi+2*fi*half,rpi+(2*fi+1)*half);
  }
}
// Layer l's attention of position p from its projections (q [NH D], kv [D], ckv / gate [D] for a KV source layer, iq
// [IH ID] / iw [IH] for an index source layer) to the heads' output o [NH D]. T: the cache's element (float on the
// reference path). Reads only slots of positions <= p (the earlier positions of a chunk wrote theirs at this layer
// already; every layer below it ran for the whole chunk first).
template <class T>
DS_NOINLINE void Flash::attn_core(Sequence& s,int l,int p,Sel& sel,const float* rp,const float* rpi,float* qh_,float* kv,const float* ckv,
                                  const float* gate,float* iq,const float* iw,float* oo) {
  auto& w=layers[l];
  T* base=static_cast<T*>(s.cache.data);
  auto at=[&](int pos,size_t off) { return base+size_t(pos)*stride+off; };
  const int half=RD/2, fi=w.ratio?1:0;
  const float *cs=rp+2*fi*half, *sn=cs+half, *ics=rpi+2*fi*half, *isn=ics+half;
  const bool src=w.ratio && w.source==l, idx=w.ratio && w.index_source==l;
  for(int a=0;a<NH;++a) rotate(qh_+a*D,D,RD,cs,sn);
  rms(kv,w.kn,D,eps); rotate(kv,D,RD,cs,sn); put(at(p,w.o_kv),kv,D);
  if(src) {
    if(w.ratio>1) { put(at(p,w.o_ckv),ckv,D); put(at(p,w.o_gate),gate,D); }
    if((p+1)%w.ratio==0) {
      float* c=cf.data();
      if(w.ratio>1) {
        for(int j=0;j<D;++j) {
          float mx=-INFINITY,sum=0,val=0;
          for(int t=p+1-w.ratio;t<=p;++t) mx=std::max(mx,float(at(t,w.o_gate)[j]));
          for(int t=p+1-w.ratio;t<=p;++t) { float z=std::exp(float(at(t,w.o_gate)[j])-mx); sum+=z; val+=z*float(at(t,w.o_ckv)[j]); }
          c[j]=val/sum;
        }
      } else {
        std::copy(ckv,ckv+D,c);  // one position: softmax weight exp(0) / 1, the row itself
      }
      rms(c,w.cn,D,eps); product(w.ik,c,ikf.data()); rms(ikf.data(),w.ikn,ID,eps);
      float *ccs=ropec.data(), *csn=ccs+half;
      angles(w.ratio?cinv:inv,p+1-w.ratio,1.f,ccs,csn);
      rotate(ikf.data(),ID,RD,ccs,csn); rotate(c,D,RD,ccs,csn);
      put(at(p,w.o_c),c,D); put(at(p,w.o_ik),ikf.data(),ID);
    } else {
      std::fill(at(p,w.o_c),at(p,w.o_c)+D,T(0)); std::fill(at(p,w.o_ik),at(p,w.o_ik)+ID,T(0));
    }
  }
  if(idx) {
    const int n=(p+1)/w.ratio, ratio=w.ratio;
    const size_t oik=layers[w.source].o_ik;
    for(int a=0;a<IH;++a) rotate(iq+a*ID,ID,RD,cs,sn);
    float* sc=s.iscore.get();
    const float norm_=std::sqrt(float(ID*IH));
    constexpr int TB=64;
    parallel_for(*core->pool,(n+TB-1)/TB,[&](int b) {
      const int t1=std::min(n,(b+1)*TB);
      for(int t=b*TB;t<t1;++t) {
        const T* k=at((t+1)*ratio-1,oik); float v=0;
        for(int a=0;a<IH;++a) v+=std::max(dotk(iq+a*ID,k,ID),0.f)*iw[a]/norm_;
        sc[t]=v;
      }
    });
    if(l==candidate && n) {
      const int nb=(n+block_size-1)/block_size;
      float* bs=s.bscore.get(); int* ord=s.order.get();
      std::fill(bs,bs+nb,-INFINITY);
      for(int t=0;t<n;++t) bs[t/block_size]=std::max(bs[t/block_size],sc[t]);
      bs[nb-1]=INFINITY;
      // the first k of a stable descending sort = the k least under (score desc, index asc); no allocation
      std::iota(ord,ord+nb,0);
      const int k=std::clamp(blocks,0,nb);
      std::nth_element(ord,ord+k,ord+nb,[bs](int a,int b2) { return bs[a]>bs[b2] || (bs[a]==bs[b2] && a<b2); });
      std::fill(s.cand.get(),s.cand.get()+nb,uint8_t(0));
      for(int j=0;j<k;++j) { s.cand[ord[j]]=1; sel.blk[j]=ord[j]; }
      sel.ncand=nb; sel.nblk=k; s.cand_of=&sel;
    }
    const bool filt=candidate>=0 && l>candidate;
    if(filt && sel.ncand && s.cand_of!=&sel) {  // the bitmap of this position's candidate blocks (another position's is there)
      std::fill(s.cand.get(),s.cand.get()+sel.ncand,uint8_t(0));
      for(int j=0;j<sel.nblk;++j) s.cand[sel.blk[j]]=1;
      s.cand_of=&sel;
    }
    int* cs_=s.sel.get(); int m=0;
    for(int t=0;t<n;++t) if(!filt || (t/block_size<sel.ncand && s.cand[t/block_size])) cs_[m++]=t;
    if(m>topk) {
      std::nth_element(cs_,cs_+topk,cs_+m,[sc](int a,int b2) { return sc[a]>sc[b2] || (sc[a]==sc[b2] && a<b2); });
      m=topk; std::sort(cs_,cs_+m);
    }
    if(sel.sel!=cs_) std::copy(cs_,cs_+m,sel.sel);
    sel.nsel=m;
  }
  int nk=0;
  for(int t=std::max(0,p-window+1);t<=p;++t) keys[nk++]=at(t,w.o_kv);
  if(w.ratio) { const size_t oc=layers[w.source].o_c; for(int i=0;i<sel.nsel;++i) keys[nk++]=at((sel.sel[i]+1)*w.ratio-1,oc); }
  {  // the heads on the pool (each head's arithmetic is the serial loop's)
    const int maxk=window+topk; const float sq=std::sqrt(float(D));
    std::fill(oo,oo+size_t(NH)*D,0.f);
    const void* const* kp=keys.data();
    parallel_for(*core->pool,NH,[&](int a) {
      float* scv=att.data()+size_t(a)*maxk; const float* qh=qh_+size_t(a)*D; float* oh=oo+size_t(a)*D;
      float mx=w.sink[a];
      for(int t=0;t<nk;++t) { scv[t]=dotk(qh,static_cast<const T*>(kp[t]),D)/sq; mx=std::max(mx,scv[t]); }
      float sum=std::exp(w.sink[a]-mx);
      for(int t=0;t<nk;++t) { scv[t]=std::exp(scv[t]-mx); sum+=scv[t]; }
      for(int t=0;t<nk;++t) { const T* k=static_cast<const T*>(kp[t]); const float pr=scv[t]/sum; for(int j=0;j<D;++j) oh[j]+=pr*float(k[j]); }
      rotate(oh,D,RD,ics,isn);
    });
  }
}
// the attention block of layer l, a single step: input xv (normed), output yv
template <class T> void Flash::attention(Sequence& s,int l) {
  auto& w=layers[l];
  const bool src=w.ratio && w.source==l, idx=w.ratio && w.index_source==l;
  const float* x=xv.data();
  {  // every projection of x in one fork-join
    Job jb[5]; int nj=0;
    jb[nj++]={&w.qa,&xb.q,x,qr.data()};
    jb[nj++]={&w.kv,&xb.q,x,kvf.data()};
    if(src) { jb[nj++]={&w.ckv,&xb.q,x,ckvf.data()}; if(w.ratio>1) jb[nj++]={&w.cgate,&xb.q,x,gatef.data()}; }
    if(idx) jb[nj++]={&w.iw,&xb.q,x,iwv.data()};
    rows(jb,nj,32,x,H);
  }
  rms(qr.data(),w.qn,QR,eps);
  {  // every projection of the normed query latent
    Job jb[2]; int nj=0;
    jb[nj++]={&w.qb,&xb.q,qr.data(),q.data()};
    if(idx) jb[nj++]={&w.iq,&xb.q,qr.data(),iqv.data()};
    rows(jb,nj,32,qr.data(),QR);
  }
  attn_core<T>(s,l,s.pos,s.cur,rope.data(),ropei.data(),q.data(),kvf.data(),ckvf.data(),gatef.data(),iqv.data(),iwv.data(),o.data());
  {  // wo_a has independent input slices per group, not one dense projection: (group, row chunk) tasks on the pool
    const int width=NH*D/OG, per=32, nc=(OR+per-1)/per;
    const bool qz=w.oa.quantised();
    if(qz) for(int g=0;g<OG;++g) xo[g].prep(o.data()+size_t(g)*width,width);
    parallel_for(*core->pool,OG*nc,[&](int t) {
      const int g=t/nc, r0=g*OR+(t%nc)*per, r1=std::min((g+1)*OR,r0+per);
      mv(w.oa,r0,r1,qz?&xo[g].q:nullptr,o.data()+size_t(g)*width,low.data()+r0,ref);
    });
    core->t.bytes_res+=w.oa.bytes();
  }
  product(w.ob,low.data(),yv.data());
}
// the output head of a step on its final normed input x: the screened head under GREEDY / TOPK with fast_head (the
// exact top k, -inf for the other rows), else every logit
void Flash::head_out(const float* x,Want want) {
  head_in.assign(x, x + H);
  if(fast_head && (want==Want::GREEDY || (want==Want::TOPK && head_topk>0))) {
    xb.prep(x,H);
    greedy_=sh.run(*core->pool,xb.q,want==Want::GREEDY?1:head_topk,output.data());
  } else {
    product(head,x,output.data(),64);
  }
}
const float* Flash::final_hidden(int i) const {
  if(i<0) return head_in.size()==(size_t)H ? head_in.data() : nullptr;
  return ver.fx.size()>=size_t(i+1)*H ? ver.fx.data()+size_t(i)*H : nullptr;
}
const float* Flash::dflash_tap(int i) const {
  if(df_taps.empty()) return final_hidden(i);
  if(i<0) return df_tap_step.size()==df_taps.size()*H ? df_tap_step.data() : nullptr;
  return ver.df_tap.size()>=size_t(i+1)*df_taps.size()*H ? ver.df_tap.data()+size_t(i)*df_taps.size()*H : nullptr;
}
bool Flash::embed_row(int32_t tok, float* out) const {
  if(tok<0 || tok>=mi.vocab) return false;
  const_cast<EmbedRows&>(embeddings).row(tok, out);
  return true;
}
int Flash::head_argmax(const float* x, float* conf) {
  product(head, x, output.data(), 64);
  int id=0;
  for(int r=1; r<mi.vocab; ++r) if(output[r]>output[id]) id=r;
  double zs=0;
  for(int r=0; r<mi.vocab; ++r) zs += std::exp((double)(output[r]-output[id]));
  if(conf) *conf = (float)(1.0/zs);
  return id;
}
int Flash::head_argmax_n(const float* hns, int n, int32_t* out_ids, float* out_conf, int vocab_limit) {
  int VO = mi.vocab;
  if (vocab_limit > 0 && vocab_limit < VO) VO = vocab_limit;
  if(!ref && gpu_head_argmax_n(gpu, head, VO, 0.f, hns, n, out_ids, out_conf)) {
    core->t.bytes_res+=head.bytes();
    return n;
  }
  return Model::head_argmax_n(hns, n, out_ids, out_conf, vocab_limit);
}
void Flash::step(State& st,int32_t tok,Want want) {
  auto& s=static_cast<Sequence&>(st);
  if(s.pos>=s.ctx || tok<0 || tok>=mi.vocab) throw std::out_of_range("DeepSeek token/context outside bounds");
  if(s.f16!=f16) throw std::logic_error("DeepSeek state made for another KV precision (before bind?)");
  ver.live=false; greedy_=-1;
  const GpuCbScope gpu_cbs(gpu_stats,gpu);
  if(gpu_stats.gpu_decode_wanted(gpu_decode,core->ns.on,H) && gpu_stats.gpu_count(gpu_pass(s,&tok,1,want,false))) return;
  embeddings.row(tok,emb.data()); core->token_start(s.pos,tok,emb.data());
  for(int a=0;a<4;++a) std::copy(emb.begin(),emb.end(),h.begin()+a*H);
  float pre[4]={.25f,.25f,.25f,.25f},next[4],post[4],comb[16],z[24];
  // the selection and candidate blocks are this position's own
  s.cur.sel=s.sel.get(); s.cur.blk=s.blk.data(); s.cur.nsel=s.cur.ncand=s.cur.nblk=0; s.cand_of=nullptr;
  rope_at(s.pos,rope.data(),ropei.data());
  GpuHalf* const GH = (!(core->force && s.pos < core->force_n)) ? dec_gpu(1) : nullptr;
  step_gh = GH;
  for(int l=0;l<NL;++l) {
    const Layer& w=layers[l];
    if(w.table) { engram_rows(w,tok,s.history.data(),erows.data()); product(w.ekv,erows.data(),ekvv.data()); engram_gate(w,h.data(),ekvv.data()); }
    for(int j=0;j<2;++j) {
      product(w.hc[j],h.data(),z,8); hc_finish(w,j,h.data(),z,next,post,comb);
      hc_pre(h.data(),pre,xv.data()); rms(xv.data(),w.norm[j],H,eps);
      if(j) {
        ra_tok=tok; ra_hist=s.history.data();
        std::memcpy(ra_post,post,sizeof(ra_post));
        std::memcpy(ra_comb,comb,sizeof(ra_comb));
        std::memcpy(ra_next,next,sizeof(ra_next));
        const float* xp = xv.data();
        float* yp = yv.data();
        if (!GH || !core->moe_chunk_gpu_run(*GH, l, 1, &xp, &yp, views[l], 0)) core->moe_step(l,xv.data(),yv.data(),views[l]);
      } else if(f16) attention<_Float16>(s,l);
      else attention<float>(s,l);
      hc_post(h.data(),yv.data(),post,comb,hn.data()); h.swap(hn); std::copy(next,next+4,pre);
    }
    for(size_t ti=0;ti<df_taps.size();++ti)
      if(df_taps[ti]==l && l<NL-1) std::memcpy(df_tap_step.data()+ti*H, h.data(), size_t(H)*4);
  }
  step_gh = nullptr;
  ra_hist=nullptr;
  if(want!=Want::NONE || !df_taps.empty()) {
    hc_pre(h.data(),pre,xv.data()); rms(xv.data(),norm,H,eps);
    for(size_t ti=0;ti<df_taps.size();++ti)
      if(df_taps[ti]<0 || df_taps[ti]==NL-1) std::memcpy(df_tap_step.data()+ti*H, xv.data(), size_t(H)*4);
    if(want!=Want::NONE) head_out(xv.data(),want);
  }
  for(int j=ng-2;j>0;--j) s.history[j]=s.history[j-1];
  if(ng>1) s.history[0]=token_map?token_map[tok]:tok;
  ++s.pos; core->token_end();
}

// ------------------------------------------------------------------------------------------------------------- chunk
// The span's per-position arrays (its streams, mixes, Engram histories, rotations, selections) and a sub-chunk's
// scratch (every intermediate of a layer for its positions; input buffers for the row kernels).
struct Flash::Span {
  int n_cap=0, sub_cap=0;
  std::vector<float> hs, pre, rope, ropei;  // [n][4H], [n][4], [n][2 RD], [n][2 RD]
  std::vector<int64_t> hist;                // [n + 1][ng - 1] the history before each position, then after the last
  std::vector<Sel> sel;                     // [n]
  std::vector<int> selb, blkb;              // [n][index_topk], [n][candidate blocks]
  std::vector<float> z, post, comb, next, xv, yv, hn, qr, q, kv, ckv, gate, iq, iw, o, low, er, ek;  // per sub-chunk position
  std::vector<XBuf> xa, xg;                 // [sub] every row phase's input; [sub][OG] wo_a's group inputs
  XQB qb;                                   // the packed batch (I16, from 6 positions; a verify from VER_PACK)
  size_t bytes() const {
    size_t b=4*(hs.capacity()+pre.capacity()+rope.capacity()+ropei.capacity())+8*hist.capacity()+sizeof(Sel)*sel.capacity()+
             4*(selb.capacity()+blkb.capacity());
    for(auto* v : {&z,&post,&comb,&next,&xv,&yv,&hn,&qr,&q,&kv,&ckv,&gate,&iq,&iw,&o,&low,&er,&ek}) b+=4*v->capacity();
    for(auto* v : {&xa,&xg}) for(auto& x : *v) b+=xq_bytes(x.cap);
    return b+qb.cap;
  }
};
size_t Flash::span_bytes() const { return sp?sp->bytes():0; }
static int k_max(int H,int QR,int OG,int OR,int NH,int D,int EK) { return std::max({4*H,H,QR,OG*OR,NH*D,EK,64}); }
double Flash::sub_bytes_per_pos() const {
  const int EK=(ng-1)*nh*ed;
  const double fl=24+4+16+4+2.0*H+4.0*H+QR+2.0*NH*D+3.0*D+IH*ID+IH+OG*OR+EK+5.0*H;
  return 4*fl+xq_bytes(k_max(H,QR,OG,OR,NH,D,EK))+OG*(double)xq_bytes(NH*D/OG);
}
double Flash::span_bytes_per_pos() const { return 4.0*(4*H+4+4*RD)+8.0*(ng-1)+sizeof(Sel)+4.0*(topk+std::max(1,blocks)); }
void Flash::span_alloc(int n,int sub) {
  if(!sp) sp=std::make_shared<Span>();
  Span& P=*sp;
  const int G=ng-1, NB=std::max(1,blocks);
  if(P.n_cap<n) {
    P.hs.resize(size_t(n)*4*H); P.pre.resize(size_t(n)*4); P.rope.resize(size_t(n)*2*RD); P.ropei.resize(size_t(n)*2*RD);
    P.hist.resize(size_t(n+1)*std::max(G,0)); P.sel.resize(n); P.selb.resize(size_t(n)*topk); P.blkb.resize(size_t(n)*NB);
    P.n_cap=n;
  }
  if(P.sub_cap<sub) {
    const size_t w=sub; const int EK=(ng-1)*nh*ed;
    P.z.resize(w*24); P.post.resize(w*4); P.comb.resize(w*16); P.next.resize(w*4);
    P.xv.resize(w*H); P.yv.resize(w*H); P.hn.resize(w*4*H); P.qr.resize(w*QR); P.q.resize(w*NH*D);
    P.kv.resize(w*D); P.ckv.resize(w*D); P.gate.resize(w*D); P.iq.resize(w*IH*ID); P.iw.resize(w*IH);
    P.o.resize(w*NH*D); P.low.resize(w*OG*OR); P.er.resize(w*std::max(EK,1)); P.ek.resize(w*5*H);
    const int K=k_max(H,QR,OG,OR,NH,D,EK);
    while((int)P.xa.size()<sub) { P.xa.emplace_back(); P.xa.back().init(K,prec); }
    while((int)P.xg.size()<sub*OG) { P.xg.emplace_back(); P.xg.back().init(NH*D/OG,prec); }
    P.sub_cap=sub;
  }
}
// m inputs into the sub-chunk's buffers xa[i] (and the packed batch), then the jobs over them in one fork-join; each
// input's rows are mv's on that input alone (run_rows_n / split / half), so a chunk's products are the single steps'
void Flash::rows_n(JobN* jb,int nj,int chunk,const float* base,size_t stride_,int K,int m,bool packed) {
  Span& P=*sp;
  GpuHalf* const GH_dec = (pf_verify && !(core->force && core->pos < core->force_n)) ? dec_gpu(m) : nullptr;
  if (GH_dec && nj <= 8) {
    const float* xf[TMAX];
    for (int i = 0; i < m; i++) xf[i] = base + (size_t)i * stride_;
    GpuHalf::DecMatJob dj[8];
    uint8_t done[8]{};
    bool ok = true;
    for (int k = 0; k < nj; k++) {
      if (jb[k].r0 != 0 || jb[k].r1 != 0) ok = false;
      dj[k] = {jb[k].w, jb[k].w->rows, xf, jb[k].out};
    }
    if (ok && GH_dec->dec_mats_run(m, dj, nj, done)) return;
    if (ok) {
      JobN rem[8];
      int nr = 0;
      for (int k = 0; k < nj; k++)
        if (!done[k]) {
          rem[nr] = jb[k];
          rem[nr].n = m;
          rem[nr].xf = xf;
          nr++;
        }
      if (nr == 0) return;
      bool qz = false;
      for (int k = 0; k < nr; k++) qz |= rem[k].w->quantised();
      const XQ* xq[TMAX];
      if (qz) parallel_for(*core->pool, m, [&](int i) { P.xa[i].prep(xf[i], K); });
      for (int i = 0; i < m; i++) xq[i] = &P.xa[i].q;
      for (int k = 0; k < nr; k++) { rem[k].xq = xq; rem[k].xb = nullptr; }
      run_rows_n(*core->pool, rem, nr, chunk, ref, &core->t.bytes_res);
      return;
    }
  }
  GpuHalf* const GH=pf_fast && !pf_verify?gpu.half():nullptr;
  if(GH) {
    bool qz=false;
    for(int k=0;k<nj;++k) qz|=jb[k].w->quantised() && !GH->holds(*jb[k].w);
    if(qz) parallel_for(*core->pool,m,[&](int i) { P.xa[i].prep(base+size_t(i)*stride_,K); });
    const XQ* xq[512]; const float* xf[512];
    std::vector<const XQ*> xqv; std::vector<const float*> xfv;
    const XQ** xqp=xq; const float** xfp=xf;
    if(m>512) { xqv.resize(m); xfv.resize(m); xqp=xqv.data(); xfp=xfv.data(); }
    for(int i=0;i<m;++i) { xqp[i]=&P.xa[i].q; xfp[i]=base+size_t(i)*stride_; }
    for(int k=0;k<nj;++k) { jb[k].n=m; jb[k].xq=xqp; jb[k].xf=xfp; jb[k].xb=nullptr; }
    if(run_rows_n_half(*core->pool,GH,jb,nj,chunk,&core->t.bytes_res)) return;
    bool qz_any=false;
    for(int k=0;k<nj;++k) qz_any|=jb[k].w->quantised();
    if(qz_any && !qz) parallel_for(*core->pool,m,[&](int i) { P.xa[i].prep(base+size_t(i)*stride_,K); });
    run_rows_n(*core->pool,jb,nj,chunk,ref,&core->t.bytes_res);
    return;
  }
  bool qz=false, gemm=false;
  for(int k=0;k<nj;++k) {
    qz|=jb[k].w->quantised();
    gemm|=jb[k].w->kind==Weight::AFF8 || jb[k].w->kind==Weight::AFF8S || jb[k].w->kind==Weight::AFF4;
  }
  const bool pk=packed && qz && gemm && K%XB==0;
  if(pk) P.qb.reserve(K,m);
  if(qz) parallel_for(*core->pool,m,[&](int i) {
    P.xa[i].prep(base+size_t(i)*stride_,K);
    if(pk) xqb_set_from(P.qb,i,P.xa[i].q);
  });
  if(pk) xqb_pad(P.qb);
  const XQ* xq[512]; const float* xf[512];
  std::vector<const XQ*> xqv; std::vector<const float*> xfv;
  const XQ** xqp=xq; const float** xfp=xf;
  if(m>512) { xqv.resize(m); xfv.resize(m); xqp=xqv.data(); xfp=xfv.data(); }
  for(int i=0;i<m;++i) { xqp[i]=&P.xa[i].q; xfp[i]=base+size_t(i)*stride_; }
  for(int k=0;k<nj;++k) { jb[k].n=m; jb[k].xq=xqp; jb[k].xf=xfp; jb[k].xb=pk?&P.qb:nullptr; }
  GpuGemm* const G=gpu && po.gpu_frac>0 && m>=po.gpu_min && !pf_verify?gpu.get():nullptr;
  run_rows_n_split(*core->pool,G,po.gpu_frac,jb,nj,chunk,ref,&core->t.bytes_res,&gacct);
}
// Layer l over positions [i0, i0 + m) of the span (absolute s.pos + i0 + i): the Engram, the attention block (its
// projections batched, its core position by position in order), the MoE block (Core::moe_chunk), with the single step's
// per-position functions in between
template <class T> void Flash::layer_chunk(Sequence& s,int l,int i0,int m,const int32_t* ids,bool packed,int names) {
  Span& P=*sp; Pool& pool=*core->pool;
  const Layer& w=layers[l];
  const int G=ng-1, EK=G*nh*ed;
  auto hs=[&](int i) { return P.hs.data()+size_t(i0+i)*4*H; };
  std::vector<float*> o1(m), o2(m), o3(m), o4(m), o5(m);
  auto outs=[&](std::vector<float*>& v,std::vector<float>& b,size_t st) { for(int i=0;i<m;++i) v[i]=b.data()+size_t(i)*st; return v.data(); };
  auto t0=clk::now();
  if(w.table) {  // the Engram: each position's rows from its own history, the projection batched, each position's gate
    parallel_for(pool,m,[&](int i) { engram_rows(w,ids[i0+i],P.hist.data()+size_t(i0+i)*G,P.er.data()+size_t(i)*EK); });
    JobN je{&w.ekv,0,nullptr,nullptr,outs(o1,P.ek,5*H)};
    rows_n(&je,1,32,P.er.data(),EK,EK,m,packed);
    parallel_for(pool,m,[&](int i) { engram_gate(w,hs(i),P.ek.data()+size_t(i)*5*H); });
  }
  for(int j=0;j<2;++j) {
    {  // the mixes of every position, then its block input
      JobN jz{&w.hc[j],0,nullptr,nullptr,outs(o1,P.z,24)};
      rows_n(&jz,1,8,P.hs.data()+size_t(i0)*4*H,4*H,4*H,m,packed);
      parallel_for(pool,m,[&](int i) {
        float* pr=P.pre.data()+size_t(i0+i)*4;
        hc_finish(w,j,hs(i),P.z.data()+size_t(i)*24,P.next.data()+size_t(i)*4,P.post.data()+size_t(i)*4,P.comb.data()+size_t(i)*16);
        hc_pre(hs(i),pr,P.xv.data()+size_t(i)*H); rms(P.xv.data()+size_t(i)*H,w.norm[j],H,eps);
      });
    }
    pf_ms_dense+=ms_since(t0); t0=clk::now();
    if(j==0) {
      const bool src=w.ratio && w.source==l, idx=w.ratio && w.index_source==l;
      {  // every projection of x
        JobN jb[5]; int nj=0;
        jb[nj++]={&w.qa,0,nullptr,nullptr,outs(o1,P.qr,QR)};
        jb[nj++]={&w.kv,0,nullptr,nullptr,outs(o2,P.kv,D)};
        if(src) { jb[nj++]={&w.ckv,0,nullptr,nullptr,outs(o3,P.ckv,D)}; if(w.ratio>1) jb[nj++]={&w.cgate,0,nullptr,nullptr,outs(o4,P.gate,D)}; }
        if(idx) jb[nj++]={&w.iw,0,nullptr,nullptr,outs(o5,P.iw,IH)};
        rows_n(jb,nj,32,P.xv.data(),H,H,m,packed);
      }
      parallel_for(pool,m,[&](int i) { rms(P.qr.data()+size_t(i)*QR,w.qn,QR,eps); });
      {  // every projection of the normed query latent
        JobN jb[2]; int nj=0;
        jb[nj++]={&w.qb,0,nullptr,nullptr,outs(o1,P.q,NH*D)};
        if(idx) jb[nj++]={&w.iq,0,nullptr,nullptr,outs(o2,P.iq,IH*ID)};
        rows_n(jb,nj,32,P.qr.data(),QR,QR,m,packed);
      }
      pf_ms_dense+=ms_since(t0); t0=clk::now();
      for(int i=0;i<m;++i) {  // the attention itself, position by position in order
        const int k=i0+i;
        attn_core<T>(s,l,s.pos+k,P.sel[k],P.rope.data()+size_t(k)*2*RD,P.ropei.data()+size_t(k)*2*RD,P.q.data()+size_t(i)*NH*D,
                     P.kv.data()+size_t(i)*D,P.ckv.data()+size_t(i)*D,P.gate.data()+size_t(i)*D,P.iq.data()+size_t(i)*IH*ID,
                     P.iw.data()+size_t(i)*IH,P.o.data()+size_t(i)*NH*D);
      }
      pf_ms_attn+=ms_since(t0); t0=clk::now();
      {  // wo_a: group g's rows over each position's slice g (rows [g OR, (g + 1) OR) of every low)
        const int width=NH*D/OG;
        const bool qz=w.oa.quantised();
        if(qz) parallel_for(pool,m*OG,[&](int t) { const int i=t/OG, g=t%OG; P.xg[t].prep(P.o.data()+size_t(i)*NH*D+size_t(g)*width,width); });
        std::vector<const XQ*> gq(size_t(m)*OG); std::vector<const float*> gf(size_t(m)*OG);
        for(int i=0;i<m;++i) for(int g=0;g<OG;++g) { gq[size_t(g)*m+i]=&P.xg[size_t(i)*OG+g].q; gf[size_t(g)*m+i]=P.o.data()+size_t(i)*NH*D+size_t(g)*width; }
        outs(o1,P.low,OG*OR);
        std::vector<JobN> jg(OG);
        for(int g=0;g<OG;++g) {
          jg[g].w=&w.oa; jg[g].n=m; jg[g].xq=gq.data()+size_t(g)*m; jg[g].xf=gf.data()+size_t(g)*m; jg[g].out=o1.data();
          jg[g].xb=nullptr; jg[g].r0=g*OR; jg[g].r1=(g+1)*OR;
        }
        run_rows_n(pool,jg.data(),OG,32,ref,nullptr);
        core->t.bytes_res+=w.oa.bytes();
      }
      JobN jo{&w.ob,0,nullptr,nullptr,outs(o2,P.yv,H)};
      rows_n(&jo,1,32,P.low.data(),OG*OR,OG*OR,m,packed);
      pf_ms_dense+=ms_since(t0); t0=clk::now();
    } else {
      std::vector<const float*> xs(m); std::vector<float*> ys(m);
      for(int i=0;i<m;++i) { xs[i]=P.xv.data()+size_t(i)*H; ys[i]=P.yv.data()+size_t(i)*H; }
      if(i0==0 && names && l+1<NL) {  // named inside moe_chunk, behind this layer's own reads
        core->span_next=l+1;
        core->span_next_router=names==2;
      }
      GpuHalf* const GH_dec = (pf_verify && !(core->force && core->pos < core->force_n)) ? dec_gpu(m) : nullptr;
      core->moe_half=pf_fast && !pf_verify?gpu.half():nullptr;
      if (!GH_dec || !core->moe_chunk_gpu_run(*GH_dec, l, m, xs.data(), ys.data(), views[l], i0))
        core->moe_chunk(l,m,xs.data(),ys.data(),views[l],nullptr,nullptr,i0);
      core->moe_half=nullptr;
      pf_ms_moe+=ms_since(t0); t0=clk::now();
    }
    parallel_for(pool,m,[&](int i) {  // the block's output into the streams; the next block's pre
      hc_post(hs(i),P.yv.data()+size_t(i)*H,P.post.data()+size_t(i)*4,P.comb.data()+size_t(i)*16,P.hn.data()+size_t(i)*4*H);
      std::memcpy(hs(i),P.hn.data()+size_t(i)*4*H,sizeof(float)*4*H);
      std::memcpy(P.pre.data()+size_t(i0+i)*4,P.next.data()+size_t(i)*4,sizeof(float)*4);
    });
  }
  pf_ms_dense+=ms_since(t0);
}
bool Flash::span_run(Sequence& s,const int32_t* ids,int n,int sub,bool want_last,bool verify,const std::vector<int>* capture,
                     const LM::StateSink* sink,const std::atomic<bool>* cancel,const PrefillProgress* progress,int prog_base,int prog_total) {
  if(n<=0) return true;
  if(s.pos+n>s.ctx) throw std::out_of_range("DeepSeek context outside bounds");
  if(s.f16!=f16) throw std::logic_error("DeepSeek state made for another KV precision (before bind?)");
  for(int i=0;i<n;++i) if(ids[i]<0 || ids[i]>=mi.vocab) throw std::out_of_range("DeepSeek token outside bounds");
  Pool& pool=*core->pool;
  sub=std::max(1,std::min(sub,n));
  span_alloc(n,sub);
  Span& P=*sp;
  const int G=ng-1, NB=std::max(1,blocks);
  {  // the streams from the embeddings, the mixes' first pre, the histories, the rotations, the selections
    for(int i=0;i<n;++i) {
      float* hh=P.hs.data()+size_t(i)*4*H;
      embeddings.row(ids[i],hh);
      for(int a=1;a<4;++a) std::memcpy(hh+size_t(a)*H,hh,sizeof(float)*H);
      for(int a=0;a<4;++a) P.pre[size_t(i)*4+a]=.25f;
      if(verify) std::memcpy(ver.embs.data()+size_t(i)*H,hh,sizeof(float)*H);
    }
    if(G>0) {
      std::copy(s.history.begin(),s.history.end(),P.hist.begin());
      for(int i=0;i<n;++i) {
        const int64_t* a=P.hist.data()+size_t(i)*G; int64_t* b=P.hist.data()+size_t(i+1)*G;
        for(int j=G-1;j>0;--j) b[j]=a[j-1];
        b[0]=token_map?token_map[ids[i]]:ids[i];
      }
    }
    parallel_for(pool,n,[&](int i) { rope_at(s.pos+i,P.rope.data()+size_t(i)*2*RD,P.ropei.data()+size_t(i)*2*RD); });
    for(int i=0;i<n;++i) P.sel[i]=Sel{P.selb.data()+size_t(i)*topk,P.blkb.data()+size_t(i)*NB,0,0,0};
    s.cand_of=nullptr;
  }
  core->pos=s.pos;
  Cache::CapsOff caps_off(core->cache);  // a span names the next layer's union: caps off for the pass
  if(verify) {  // names inside a verify pass (the routers read the embeddings now, before the layers)
    const float* es[TMAX];
    for(int i=0;i<n;++i) es[i]=ver.embs.data()+size_t(i)*H;
    core->chunk_start(n,ids,es);
  }
  const bool multi=sub<n;
  core->span_mode=multi;
  Cache::ChunkClock span_clock(core->cache,core->tok_clock+n-1);  // the whole span is one token to the policy
  const int names=po.names_for(n,multi);
  MoePass moe_pass(*core,po);
  const Prec sp_prec=(verify && !ref && core->ns.on && n>=2)?Prec::I8:prec;
  struct PrecGuard {
    Core* c; Prec p; std::vector<XBuf>& xa; Prec orig;
    ~PrecGuard() { c->o.prec=p; for(auto& x:xa) x.q.prec=orig; }
  } prec_guard{core,core->o.prec,P.xa,prec};
  core->o.prec=sp_prec;
  if(!ref) for(auto& x:P.xa) x.q.prec=sp_prec;
  const int df_pf_k=(!verify && !df_taps.empty())?std::min(64,n):0, df_pf_s0=n-df_pf_k;
  if(df_pf_k>0) { df_pf_tap.assign(size_t(df_pf_k)*df_taps.size()*H, 0.f); df_pf_n=df_pf_k; }
  // a verify pass (n <= 8) is bound by the weights' bytes: the multi-vector kernels up to VER_PACK - 1 positions, the
  // packed ones from VER_PACK (the same bits either way), in the projections and in the experts
  if(verify) core->chunk_pack_affine=core->chunk_pack_shared=VER_PACK;
  const bool packed_ok=!ref && sp_prec==Prec::I16;
  pf_verify=verify;
  if(gpu) gpu->set_kernel(po.gpu_kernel);
  for(int l=0;l<NL;++l) {
    if(core->cache.budget_req.load(std::memory_order_relaxed)>=0) core->cache.apply_budget();
    for(int i0=0;i0<n;i0+=sub) {
      const int m=std::min(sub,n-i0);
      const bool packed=packed_ok && m>=(verify?VER_PACK:6);
      if(f16) layer_chunk<_Float16>(s,l,i0,m,ids,packed,names);
      else layer_chunk<float>(s,l,i0,m,ids,packed,names);
    }
    core->span_unname(l);  // its union pins and its names
    if(!df_taps.empty() && l<NL-1) {
      if(verify) {
        if(ver.df_tap.size()<size_t(n)*df_taps.size()*H) ver.df_tap.assign(size_t(n)*df_taps.size()*H, 0.f);
        for(size_t ti=0;ti<df_taps.size();++ti)
          if(df_taps[ti]==l)
            for(int i=0;i<n;++i)
              std::memcpy(ver.df_tap.data()+(size_t(i)*df_taps.size()+ti)*H, P.hs.data()+size_t(i)*4*H, size_t(H)*4);
      } else if(df_pf_k>0) {
        for(size_t ti=0;ti<df_taps.size();++ti)
          if(df_taps[ti]==l)
            for(int i=df_pf_s0;i<n;++i)
              std::memcpy(df_pf_tap.data()+(size_t(i-df_pf_s0)*df_taps.size()+ti)*H, P.hs.data()+size_t(i)*4*H, size_t(H)*4);
      }
    }
    if(multi && progress && *progress) (*progress)(prog_base+int((long)n*(l+1)/NL),prog_total,0.0);
    if(cancel && multi && cancel->load() && l+1<NL) {  // stop: pos and the history were not moved (the slots past pos are unread)
      core->span_unname(l+1);
      core->span_mode=false;
      return false;
    }
  }
  core->span_mode=false;
  auto th=clk::now();
  if(verify) {  // every position's logits, as step() computes them under the pass's Want
    const XQ* xq[TMAX]; const float* xf[TMAX]; float* lo[TMAX];
    ver.fx.resize(size_t(n)*H);
    for(int i=0;i<n;++i) {
      float* x=P.xv.data()+size_t(i)*H;
      hc_pre(P.hs.data()+size_t(i)*4*H,P.pre.data()+size_t(i)*4,x); rms(x,norm,H,eps);
      std::memcpy(ver.fx.data()+size_t(i)*H, x, size_t(H)*sizeof(float));
      for(size_t ti=0;ti<df_taps.size();++ti)
        if(df_taps[ti]<0 || df_taps[ti]==NL-1)
          std::memcpy(ver.df_tap.data()+(size_t(i)*df_taps.size()+ti)*H, x, size_t(H)*4);
      P.xa[i].prep(x,H);
      xq[i]=&P.xa[i].q; xf[i]=x; lo[i]=ver.lg.data()+size_t(i)*mi.vocab;
    }
    if(fast_head && (ver.want==Want::GREEDY || (ver.want==Want::TOPK && head_topk>0))) {
      const double hb0=sh.bytes;
      sh.run_n(pool,xq,n,ver.want==Want::GREEDY?1:head_topk,lo,ver.best,nullptr);
      ver.head_bytes+=sh.bytes-hb0;
      ver.hb_last=0;  // (the screen's bytes are not in bytes_res)
    } else {
      const bool pk=packed_ok && n>=(verify?VER_PACK:2) && H%256==0 && (head.kind==Weight::AFF8 || head.kind==Weight::AFF8S);
      if(pk) {
        P.qb.reserve(H,n);
        for(int i=0;i<n;++i) xqb_set_from(P.qb,i,*xq[i]);
        xqb_pad(P.qb);
      }
      JobN jh{&head,n,xq,xf,lo,pk?&P.qb:nullptr};
      double hb=0;
      run_rows_n(pool,&jh,1,64,ref,&hb);
      core->t.bytes_res+=hb; ver.head_bytes+=hb; ver.hb_last=hb;
      for(int i=0;i<TMAX;++i) ver.best[i]=-1;
    }
  } else if(want_last) {  // the last position's logits, as step() computes them under Want::LAST
    float* x=P.xv.data();
    if(df_pf_k>0) {
      bool need_fin=false;
      for(int tid:df_taps) if(tid<0 || tid==NL-1) need_fin=true;
      for(int p=0;p<df_pf_k;++p) {
        if(need_fin || p+1==df_pf_k) {
          hc_pre(P.hs.data()+size_t(df_pf_s0+p)*4*H,P.pre.data()+size_t(df_pf_s0+p)*4,x); rms(x,norm,H,eps);
        }
        if(need_fin)
          for(size_t ti=0;ti<df_taps.size();++ti)
            if(df_taps[ti]<0 || df_taps[ti]==NL-1)
              std::memcpy(df_pf_tap.data()+(size_t(p)*df_taps.size()+ti)*H, x, size_t(H)*4);
      }
      std::memcpy(df_tap_step.data(), df_pf_tap.data()+size_t(df_pf_k-1)*df_taps.size()*H, df_taps.size()*H*4);
    } else {
      hc_pre(P.hs.data()+size_t(n-1)*4*H,P.pre.data()+size_t(n-1)*4,x); rms(x,norm,H,eps);
    }
    head_out(x,Want::LAST);
  }
  pf_ms_dense+=ms_since(th);
  if(G>0) {
    std::copy(P.hist.begin()+size_t(n)*G,P.hist.begin()+size_t(n+1)*G,s.history.begin());
    if(verify) std::copy(P.hist.begin(),P.hist.begin()+size_t(n+1)*G,ver.hist.begin());
  }
  if(capture && sink && *sink)  // the fixed state (the Engram history) after each captured position
    for(int e : *capture)
      if(e>0 && e<=n) (*sink)(s.pos+e,0,G>0?(const void*)(P.hist.data()+size_t(e)*G):nullptr,size_t(std::max(G,0))*sizeof(int64_t));
  embeddings.row(ids[n-1],emb.data());  // the routers' `emb` of the last position (as a step leaves it)
  s.pos+=n;
  core->chunk_end(n);
  n_chunks+=(n+sub-1)/sub;
  return true;
}
bool Flash::prefill(State& st,const int32_t* ids,int n,bool want_logits,const std::vector<int>& capture,const LM::StateSink& sink,
                    PrefillStats* pst,const std::atomic<bool>* cancel) {
  auto& s=static_cast<Sequence&>(st);
  ver.live=false;
  // with the screened head on, the next token is greedy(): the prompt's last logits are the full head's, so their argmax
  // (lowest index on a tie) is it
  auto argmax=[&]() { int id=0; for(int r=1;r<mi.vocab;++r) if(output[r]>output[id]) id=r; return id; };
  if(po.chunk<=1 || n<=1 || (core->force && s.pos<core->force_n)) {
    const bool r=Model::prefill(st,ids,n,want_logits,capture,sink,pst,cancel);  // single steps
    if(r && fast_head && want_logits && n>0) greedy_=argmax();
    return r;
  }
  greedy_=-1;
  const double br0=core->t.bytes_res, be0=core->t.bytes_exp;
  const double ma0=pf_ms_attn, mm0=pf_ms_moe, md0=pf_ms_dense;
  const long c0=n_chunks;
  int spans=0;
  bool fast=po.fast && core->ns.on && !ref;
  if(fast && !gpu.half()) {
    bool handled=false; std::string e;
    if(!prefill_option("prefill_fast","1",po,gpu,R.base,R.size,core,handled,e)) {
      fprintf(stderr,"dmeng: the fast prompt path is off (%s)\n",e.c_str());
      po.fast=false;
    }
    fast=po.fast && gpu.half();
  }
  pf_fast=fast;
  // the scratch bounded by memory (prompt_plan, every family's rule): a sub-chunk's per-position intermediates, the
  // span's streams and per-position arrays
  PromptBytes pb;
  pb.sub=sub_bytes_per_pos();
  pb.span=span_bytes_per_pos();
  pb.held=(double)span_bytes();
  const PromptPlan plan=prompt_plan(po,n,pb);
  if(plan.lend) {
    if(fast && gpu.half()) gpu.half()->touch();
    if(gpu) gpu->touch();
  }
  PromptLoan loan(*core,plan.lend);
  PrefillOpts o=po;
  o.span=plan.span;
  const bool ok=prefill_spans(*core,n,capture,cancel,o,[&](int done,int m,bool last,const std::vector<int>& cap_rel) {
    if(m==1) {
      step(st,ids[done],last && want_logits?Want::LAST:Want::NONE);
      n_chunks++;
      if(sink && !cap_rel.empty()) {
        std::vector<uint8_t> blob(fixed_bytes(st));
        save_fixed(st,blob.data());
        sink(s.pos,0,blob.data(),blob.size());
      }
      return true;
    }
    return span_run(s,ids+done,m,plan.chunk,last && want_logits,false,&cap_rel,&sink,cancel,pst?&pst->progress:nullptr,done,n);
  },pst,&spans);
  if(pst) {
    const double np_=std::max(1,pst->positions);
    pst->chunks=int(n_chunks-c0);
    std::ostringstream js;
    js<<"{\"chunk\":"<<plan.chunk<<",\"chunk_asked\":"<<po.chunk<<",\"span\":"<<plan.span<<",\"span_asked\":"<<po.span<<",\"spans\":"<<spans
      <<",\"union_batches\":"<<core->n_union_batches<<",\"mb_read\":"<<pst->mb_read<<",\"read_mb_per_pos\":"<<pst->mb_read/np_
      <<",\"expert_touched_mb_per_pos\":"<<(core->t.bytes_exp-be0)/MB/np_<<",\"resident_touched_mb_per_pos\":"<<(core->t.bytes_res-br0)/MB/np_
      <<",\"wait_ms\":"<<pst->ms_wait<<",\"stages_ms\":{\"attn\":"<<pf_ms_attn-ma0<<",\"moe\":"<<pf_ms_moe-mm0<<",\"dense\":"<<pf_ms_dense-md0
      <<"},\"held_mb\":{\"scratch\":"<<span_bytes()/MB<<",\"lent\":"<<plan.lend/MB<<"}}";
    pst->json=js.str();
  }
  pf_fast=false;
  if(po.release) {
    sp.reset();
    if(gpu) gpu->trim();
    if(gpu.half()) gpu.half()->trim();
  }
  if(ok && fast_head && want_logits) greedy_=argmax();
  return ok;
}

// ------------------------------------------------------------------------------------------------- the pass on the GPU
// step() (n = 1) and a verify in persistent command buffers: the streams, mixes, projections and attention live in GpuHalf's
// workspace, the KV slots are written into the state's own memory, and the experts are routed on the GPU (dec_route_moe) as
// long as they are in the slab. A layer that needs a record not in memory stops the pass there (everything encoded behind it
// does nothing): its routing, reads and experts then run as moe_chunk_gpu_run's, and the pass goes on behind it. Half-precision
// weights and inputs with fp32 sums, fp32 for the rest: the CPU path's arithmetic, not its bits.
// The slots written lie at or past pos, and pos and the Engram history move only once the whole pass is done, so after `false`
// the CPU path computes the same positions from an untouched state.
// rows [r0, r0 + n) of w as a matrix of their own
static Weight rows_of(const Weight& w, int r0, int n) {
  Weight v = w;
  v.rows = n;
  const size_t r = (size_t)r0, K = (size_t)w.cols;
  auto at = [&](const void* p, size_t row) { return p ? (const uint8_t*)p + r * row : nullptr; };
  switch (w.kind) {
    case Weight::BF16: case Weight::F16: v.w = at(w.w, K * 2); break;
    case Weight::F32: v.w = at(w.w, K * 4); break;
    case Weight::AFF8: v.c = at(w.c, K), v.s = at(w.s, K / 64 * 2), v.b = at(w.b, K / 64 * 2); break;
    case Weight::AFF4: v.c = at(w.c, K / 2), v.s = at(w.s, K / 64 * 2), v.b = at(w.b, K / 64 * 2); break;
    case Weight::MXFP8: v.c = at(w.c, K), v.s = at(w.s, K / 32); break;
    case Weight::MXFP4: v.c = at(w.c, K / 2), v.s = at(w.s, K / 32); break;
    case Weight::NVFP4: v.c = at(w.c, K / 2), v.s = at(w.s, K / 16); break;
    default: v = Weight(); break;  // (not one the GPU takes)
  }
  return v;
}
// the constant tensors in the GPU's buffer and whether every matrix is one its kernels take; once per model
bool Flash::gpu_const(GpuHalf& G) {
  if (gc_.ready) return gc_.ok;
  gc_.ready = true;
  gc_.why = G.dec_ds_why();
  if (gc_.why.empty() && (mi.experts > 512 || mi.top_k > 16)) gc_.why = "routing of " + std::to_string(mi.experts) + " experts, " + std::to_string(mi.top_k) + " picks";
  gc_.ok = gc_.why.empty();
  G.dec_const_reset();
  gc_.lw.resize(NL);
  for (int l = 0; l < NL && gc_.ok; ++l) {
    const Layer& w = layers[l];
    GpuConst::L& g = gc_.lw[l];
    const bool src = w.ratio && w.source == l, idx = w.ratio && w.index_source == l;
    std::vector<std::pair<const char*, const Weight*>> ws = {{"hc 0", &w.hc[0]}, {"hc 1", &w.hc[1]}, {"wq_a", &w.qa}, {"wq_b", &w.qb}, {"wkv", &w.kv},
                                                            {"wo_b", &w.ob}, {"router", &w.router}, {"shared gate", &w.sg}, {"shared up", &w.su},
                                                            {"shared down", &w.sd}};
    if (src) ws.insert(ws.end(), {{"ckv", &w.ckv}, {"index key", &w.ik}});
    if (src && w.ratio > 1) ws.push_back({"cgate", &w.cgate});
    if (idx) ws.insert(ws.end(), {{"index query", &w.iq}, {"index weight", &w.iw}});
    if (w.table) ws.push_back({"engram kv", &w.ekv});
    for (int o = 0; o < OG; ++o) g.oa.push_back(rows_of(w.oa, o * OR, OR));
    for (auto& o : g.oa) ws.push_back({"wo_a group", &o});
    for (const auto& [name, m] : ws) {
      if (gc_.ok && !G.dec_supports(*m)) gc_.ok = false, gc_.why = gpu_weight_why("layer " + std::to_string(l) + " " + name, *m);
      gc_.bytes += (double)m->bytes();
    }
    for (int j = 0; j < 2; ++j) g.norm[j] = G.dec_const(w.norm[j], (size_t)H * 4);
    g.qn = G.dec_const(w.qn, (size_t)QR * 4), g.kn = G.dec_const(w.kn, (size_t)D * 4), g.sink = G.dec_const(w.sink, (size_t)NH * 4);
    if (src) g.cn = G.dec_const(w.cn, (size_t)D * 4), g.ikn = G.dec_const(w.ikn, (size_t)ID * 4);
    if (w.table) {
      std::vector<float> e((size_t)4 * H);
      for (size_t i = 0; i < e.size(); ++i) e[i] = w.eq[i] * w.ek[i];
      g.eng = G.dec_const(e.data(), e.size() * 4);
    }
  }
  gc_.fnorm = G.dec_const(norm, (size_t)H * 4);
  return gc_.ok;
}

bool Flash::gpu_pass(Sequence& s, const int32_t* ids, int n, Want want, bool verify) {
  const int pos0 = s.pos, NE = mi.experts, K = mi.top_k, I = core->mi.formats[0].I, SI = mi.shared_inter, V = mi.vocab;
  auto decline = [&](std::string why) { return gpu_stats.gpu_decline(std::move(why)); };
  if (ref) return decline("reference kernels");
  if (n < 1 || n > TMAX) return decline("a pass of " + std::to_string(n) + " positions");
  if (!f16 || !s.f16) return decline("keys and values not half precision");
  if (core->force && pos0 < core->force_n) return decline("forced routing");
  if (pos0 + n > s.ctx) return decline("the context is full");
  if (core->cache.mem == Mem::FILE) return decline("expert memory: file (no slab)");
  GpuHalf* const GH = dec_gpu(n);
  if (!GH) return gpu_stats.gpu_decline_setup(gpu);
  if (gc_.ready && !gc_.ok) return decline(gc_.why);
  GpuHalf& G = *GH;
  for (int l = 0; l < NL; ++l) {  // every layer's records in one slab the GPU reads
    const SlotPool& P = core->cache.pool(l);
    if (!P.preg.empty() || !P.slab) return decline("layer " + std::to_string(l) + ": its expert slots are not one slab");
    if (!G.wrap(P.slab, P.slab_bytes)) return decline("layer " + std::to_string(l) + ": its expert slab could not be wrapped");
  }
  if (!gpu_const(G)) return decline(gc_.why);
  // fast mode's compensator, its three matrices a layer beside the experts; where the GPU does not take them, the CPU path
  const bool comp = core->ns.on && core->comp.loaded;
  if (comp && gc_.rc != core->comp.w.data()) {
    const auto& c = core->comp;
    const size_t m = (size_t)c.inter * H;
    bool ok = c.nl == NL && c.d == H && !c.w.empty() && G.wrap(c.w.data(), c.w.size() * sizeof(_Float16));
    for (int l = 0; l < NL && ok; ++l) {
      const _Float16* b = c.w.data() + (size_t)l * 3 * m;
      GpuConst::L& g = gc_.lw[l];
      g.rc_g = {Weight::F16, c.inter, H, nullptr, nullptr, nullptr, b};
      g.rc_u = {Weight::F16, c.inter, H, nullptr, nullptr, nullptr, b + m};
      g.rc_d = {Weight::F16, H, c.inter, nullptr, nullptr, nullptr, b + 2 * m};
      ok = G.dec_supports(g.rc_g) && G.dec_supports(g.rc_u) && G.dec_supports(g.rc_d);
    }
    if (!ok) return decline("compensator matrices (" + std::to_string(c.inter) + " x " + std::to_string(c.d) + ")");
    gc_.rc = c.w.data();
  }
  const int RI = comp ? core->comp.inter : 0;
  if (gpu_state_ != s.uid) {
    G.dec_state_reset();
    gpu_state_ = s.uid;
  }
  static const bool prof = getenv("DMENG_GPU_PROFILE") != nullptr;
  const auto pt0 = clk::now();
  if (prof) G.dec_reset_prof();

  const size_t N = (size_t)n, half = (size_t)RD / 2, width = (size_t)NH * D / OG;
  const int EK = std::max(0, ng - 1) * nh * ed, NT = (int)df_taps.size();
  std::vector<int> eng;  // the Engram layers
  for (int l = 0; l < NL; ++l) if (layers[l].table) eng.push_back(l);
  // ---- the attention's sizes, layer by layer
  std::vector<DsAttnCfg> ac(NL);
  size_t attn_bytes = 0;
  int max_groups = 0;
  uint32_t cand_ld = 1;
  std::vector<int> group_ratios;  // the ratios whose groups the pass completes: a table of rotations each
  for (int l = 0; l < NL; ++l) {
    const Layer& w = layers[l];
    if (!w.ratio) continue;
    max_groups = std::max(max_groups, (pos0 + n) / w.ratio);
    if (std::find(group_ratios.begin(), group_ratios.end(), w.ratio) == group_ratios.end()) group_ratios.push_back(w.ratio);
  }
  if (candidate >= 0) cand_ld = (uint32_t)(max_groups / block_size + 1);
  for (int l = 0; l < NL; ++l) {
    const Layer& w = layers[l];
    const GpuConst::L& g = gc_.lw[l];
    DsAttnCfg& c = ac[l];
    c.n = n, c.NH = NH, c.D = D, c.RD = RD, c.OG = OG, c.window = window, c.ratio = w.ratio, c.pos = pos0, c.ctx = s.ctx;
    c.src = w.ratio && w.source == l, c.idx = w.ratio && w.index_source == l;
    c.IH = IH, c.ID = ID, c.topk = topk, c.blocks = blocks, c.block = std::max(1, block_size), c.cand_ld = cand_ld;
    c.cmode = candidate < 0 || l < candidate ? 0 : l == candidate ? 1 : 2;
    c.eps = eps, c.C = static_cast<_Float16*>(s.cache.data), c.stride = stride, c.o_kv = w.o_kv;
    if (c.src) c.o_ckv = w.ratio > 1 ? w.o_ckv : 0, c.o_gate = w.ratio > 1 ? w.o_gate : 0, c.ik = &w.ik;
    if (w.ratio) c.o_c = layers[w.source].o_c, c.o_ik = layers[w.source].o_ik;
    c.kn_coff = g.kn, c.cn_coff = g.cn, c.ikn_coff = g.ikn, c.sink_coff = g.sink;
    if (std::string why = G.dec_ds_attn_why(c); !why.empty()) return decline("layer " + std::to_string(l) + " attention: " + why);
    attn_bytes = std::max(attn_bytes, c.scratch_bytes());
  }

  // ---- the workspace
  std::vector<std::pair<size_t*, size_t>> regs;
  auto reg = [&](size_t& off, size_t bytes) { regs.push_back({&off, bytes}); };
  size_t h_f, pre_f, z_f, nh_h, blk_f, x_h, qr_f, qr_h, q_f, kv_f, ckv_f, gate_f, iq_f, iw_f, o_h, low_h, rlog_f, rope_f[2], sel_u, nsel_u, cand_u, er_h = 0, ek_f = 0,
      hn_f, hn_h, taps_f = 0, lg_f = 0, mix_s, attn_s, moe_s;
  std::vector<size_t> grope_f(group_ratios.size());
  struct App { size_t x_f, picked, scratch; };
  std::vector<App> ap(NL);
  const bool hooked = core->hook != nullptr;
  const size_t route_s = GpuHalf::dec_route_scratch(n, H, NE, K, I, SI, RI);
  const size_t moe_bytes = N * (K + 2) * (size_t)(std::max({I, SI, RI}) + H) * 2 + N * (K + 2) * 64 + ((size_t)2 << 20);
  DsMixCfg mc;
  mc.n = n, mc.H = H, mc.iters = sinkhorn, mc.eps = eps, mc.hc_eps = hc_eps;
  reg(h_f, N * 4 * H * 4), reg(pre_f, N * 16), reg(z_f, N * 24 * 4), reg(nh_h, N * 4 * H * 2), reg(blk_f, N * H * 4), reg(x_h, N * H * 2);
  reg(qr_f, N * QR * 4), reg(qr_h, N * QR * 2), reg(q_f, N * NH * D * 4), reg(kv_f, N * D * 4), reg(ckv_f, N * D * 4), reg(gate_f, N * D * 4);
  reg(iq_f, N * IH * ID * 4), reg(iw_f, N * IH * 4), reg(o_h, N * NH * D * 2), reg(low_h, N * OG * OR * 2), reg(rlog_f, N * (NE + 1) * 4);
  reg(rope_f[0], N * 2 * half * 4), reg(rope_f[1], N * 2 * half * 4);
  for (size_t j = 0; j < grope_f.size(); ++j) reg(grope_f[j], (N + 1) * 2 * half * 4);
  reg(sel_u, N * topk * 4), reg(nsel_u, N * 4), reg(cand_u, N * cand_ld * 4);
  if (!eng.empty()) reg(er_h, eng.size() * N * EK * 2), reg(ek_f, N * 5 * H * 4);
  reg(hn_f, N * H * 4), reg(hn_h, N * H * 2);
  for (int l = 0; l < NL; ++l) {
    if (hooked || l == 0) reg(ap[l].x_f, N * H * 4);
    reg(ap[l].picked, N * K * 12), reg(ap[l].scratch, route_s);
  }
  const bool need_hn = want != Want::NONE || NT > 0;
  const bool use_sh = fast_head && (want == Want::GREEDY || (want == Want::TOPK && head_topk > 0));
  const bool gpu_head = want != Want::NONE && !use_sh && G.dec_supports(head);
  if (NT) reg(taps_f, N * NT * H * 4);
  if (gpu_head) reg(lg_f, N * V * 4);
  reg(mix_s, mc.scratch_bytes()), reg(attn_s, attn_bytes), reg(moe_s, moe_bytes);
  size_t ws = 4096;
  for (auto& r : regs) ws += r.second + 256;
  auto tl = [](size_t rows) { return rows / 8 + 1; };  // (one command buffer's products: at least 8 rows per tile)
  const size_t mu = N * K, mu2 = n > 1 ? mu / 2 : 0;
  const size_t mats = 2 * tl(24) + tl(QR) + 3 * tl(D) + 2 * tl(IH) + tl((size_t)NH * D) + tl((size_t)IH * ID) + tl(ID) + OG * tl(OR) + tl(H) + tl(NE) +
                      tl((size_t)5 * H) + tl(SI) + tl(RI) + 2 * tl(H);
  const size_t tiles = (size_t)(NL + 1) * (mats + (mu + mu2) * (tl(I) + tl(H)) + 256) + tl(V);
  if (!G.dec_begin_pass(ws, (size_t)(NL + 1) * (2 * (mu + mu2) + OG + 32) + 32, tiles)) return decline("a workspace of " + std::to_string(ws >> 20) + " MB");
  for (auto& r : regs) *r.first = G.dec_alloc(r.second);
  if (!hooked) for (int l = 1; l < NL; ++l) ap[l].x_f = ap[0].x_f;  // (what need not outlive the layer is shared)
  auto fp = [&](size_t off) { return static_cast<float*>(G.dec_ptr(off)); };
  mc.h_off = h_f, mc.blk_off = blk_f, mc.z_off = z_f, mc.pre_off = pre_f, mc.scratch_off = mix_s;

  // ---- the pass's inputs: the embeddings, the rotations, the Engram rows of every position (each after its own history)
  const int EG = std::max(0, ng - 1);
  std::vector<int64_t> hist((size_t)(n + 1) * EG);
  std::copy(s.history.begin(), s.history.end(), hist.begin());
  for (int i = 0; i < n && EG; ++i) {
    const int64_t* a = hist.data() + (size_t)i * EG;
    int64_t* b = hist.data() + (size_t)(i + 1) * EG;
    for (int j = EG - 1; j > 0; --j) b[j] = a[j - 1];
    b[0] = token_map ? token_map[ids[i]] : ids[i];
  }
  for (int i = 0; i < n; ++i) {
    float* hh = fp(h_f) + (size_t)i * 4 * H;
    embeddings.row(ids[i], hh);
    for (int a = 1; a < 4; ++a) std::memcpy(hh + (size_t)a * H, hh, sizeof(float) * H);
    for (int a = 0; a < 4; ++a) fp(pre_f)[i * 4 + a] = .25f;
    if (verify) std::memcpy(ver.embs.data() + (size_t)i * H, hh, sizeof(float) * H);
    for (int f = 0; f < 2; ++f) {
      float* t = fp(rope_f[f]) + (size_t)i * 2 * half;
      angles(f ? cinv : inv, pos0 + i, 1.f, t, t + half);
    }
  }
  for (size_t j = 0; j < group_ratios.size(); ++j)
    for (int r = group_ratios[j], b = pos0 / r; b < (pos0 + n) / r; ++b) {
      float* t = fp(grope_f[j]) + (size_t)(b - pos0 / r) * 2 * half;
      angles(cinv, b * r, 1.f, t, t + half);
    }
  std::memset(G.dec_ptr(nsel_u), 0, N * 4);
  std::memset(G.dec_ptr(cand_u), 0, N * cand_ld * 4);
  if (!eng.empty())
    parallel_for(*core->pool, (int)eng.size() * n, [&](int t) {  // (the tables are read here, all layers at once)
      static thread_local std::vector<float> rowsb;
      rowsb.resize(EK);
      const int i = t % n;
      engram_rows(layers[eng[t / n]], ids[i], hist.data() + (size_t)i * EG, rowsb.data());
      put(static_cast<_Float16*>(G.dec_ptr(er_h)) + (size_t)t * EK, rowsb.data(), EK);
    });
  std::unique_ptr<Cache::CapsOff> caps_off;  // a verify's clock and caps, as span_run's
  std::unique_ptr<Cache::ChunkClock> clock;
  embeddings.row(ids[n - 1], emb.data());  // (the routers' `emb` of the last position)
  if (verify) {
    core->pos = pos0;
    caps_off.reset(new Cache::CapsOff(core->cache));
    const float* es[TMAX];
    for (int i = 0; i < n; ++i) es[i] = ver.embs.data() + (size_t)i * H;
    core->chunk_start(n, ids, es);
    clock.reset(new Cache::ChunkClock(core->cache, core->tok_clock + n - 1));
  } else {
    core->token_start(pos0, ids[0], emb.data());
  }

  // ---- encoding
  // the mix behind block j of layer l (j < 0: none) and / or the input of the block with norm `w`
  auto mix = [&](int l, int j, bool pre, size_t w, size_t nh, size_t xf, size_t xh) {
    mc.post = j >= 0, mc.pre = pre;
    if (j >= 0) mc.scale = layers[l].scale[j], mc.base = layers[l].base[j];
    mc.w_coff = w, mc.nh_off = nh, mc.x_f_off = xf, mc.x_h_off = xh;
    G.dec_ds_mix(mc);
  };
  auto taps = [&](int l) {  // the first stream behind layer l
    for (int ti = 0; ti < NT; ++ti)
      if (df_taps[ti] == l) G.dec_copy_tap(n, H, 4 * H, NT, ti, h_f, taps_f);
  };
  // layer l up to its router's logits, with what is left of layer l - 1 (its experts' output into the streams)
  auto encode_pre = [&](int l) -> bool {
    const Layer& w = layers[l];
    const GpuConst::L& g = gc_.lw[l];
    if (w.table) {
      if (l) mix(l - 1, 1, false, 0, GPU_NONE, GPU_NONE, GPU_NONE), taps(l - 1);
      const size_t e = (size_t)(std::find(eng.begin(), eng.end(), l) - eng.begin());
      G.dec_mat(w.ekv, 5 * H, n, er_h + e * N * EK * 2, ek_f, (uint32_t)(5 * H));
      G.dec_ds_engram(n, H, eps, h_f, ek_f, g.eng);
      mix(l, -1, true, g.norm[0], nh_h, GPU_NONE, x_h);
    } else {
      mix(l - 1, l ? 1 : -1, true, g.norm[0], nh_h, GPU_NONE, x_h);
      if (l) taps(l - 1);
    }
    DsAttnCfg& c = ac[l];
    G.dec_mat(w.hc[0], 24, n, nh_h, z_f, 24);
    G.dec_mat(w.qa, QR, n, x_h, qr_f, (uint32_t)QR);
    G.dec_mat(w.kv, D, n, x_h, kv_f, (uint32_t)D);
    if (c.src) G.dec_mat(w.ckv, D, n, x_h, ckv_f, (uint32_t)D);
    if (c.src && w.ratio > 1) G.dec_mat(w.cgate, D, n, x_h, gate_f, (uint32_t)D);
    if (c.idx) G.dec_mat(w.iw, IH, n, x_h, iw_f, (uint32_t)IH);
    GpuHalf::DecNormCfg q;
    q.n = n, q.H = QR, q.eps = eps, q.x_off = qr_f, q.w_coff = g.qn, q.y_h_off = qr_h, q.ldx_i = q.ldy_i = (uint32_t)QR;
    G.dec_ink_norm(q);
    G.dec_mat(w.qb, NH * D, n, qr_h, q_f, (uint32_t)(NH * D));
    if (c.idx) G.dec_mat(w.iq, IH * ID, n, qr_h, iq_f, (uint32_t)(IH * ID));
    c.q_off = q_f, c.kv_off = kv_f, c.ckv_off = ckv_f, c.gate_off = gate_f, c.iq_off = iq_f, c.iw_off = iw_f;
    c.rope_off = rope_f[w.ratio ? 1 : 0], c.sel_off = sel_u, c.nsel_off = nsel_u, c.cand_off = cand_u, c.out_h_off = o_h;
    if (w.ratio) c.grope_off = grope_f[std::find(group_ratios.begin(), group_ratios.end(), w.ratio) - group_ratios.begin()];
    c.scratch_off = attn_s, c.scratch_end = attn_s + attn_bytes;
    if (!G.dec_ds_attn(c)) return false;
    for (int o = 0; o < OG; ++o)
      G.dec_mat(g.oa[o], OR, n, o_h + (size_t)o * N * width * 2, low_h + (size_t)o * OR * 2, (uint32_t)(OG * OR), true, GpuHalf::POST_HALF);
    G.dec_barrier();
    G.dec_mat(w.ob, H, n, low_h, blk_f, (uint32_t)H);
    mix(l, 0, true, g.norm[1], nh_h, ap[l].x_f, x_h);
    G.dec_mat(w.hc[1], 24, n, nh_h, z_f, 24);
    G.dec_mat(w.router, NE, n, x_h, rlog_f, (uint32_t)(NE + 1));
    return true;
  };
  auto route = [&](int l) -> bool {  // the experts routed on the GPU (false: nothing encoded)
    const MoeView& mv = views[l];
    const Approx& ns = core->ns;
    const Cache& cache = core->cache;
    const SlotPool& P = cache.pool(l);
    const ExpertFormat& F = core->mi.formats[core->mi.layer_fmt[l]];
    if (F.fmt != Fmt::MXFP4 && F.fmt != Fmt::AFF4 && F.fmt != Fmt::AFF8) return false;
    const GpuConst::L& g = gc_.lw[l];
    static thread_local std::vector<int32_t> tab;
    tab.resize(NE);
    const bool tiers = cache.two_plane && cache.tp_layer[l];
    for (int e = 0; e < NE; ++e) {
      const int sl = cache.slot_of(l, e);
      tab[e] = sl >= 0 && sl < P.n && cache.ready(l, sl) ? sl : -1;
      if (tiers && tab[e] >= 0 && cache.tp_tier[cache.layer_pool[l]][sl] != 2) tab[e] |= GpuHalf::SLOT_COARSE;
    }
    const Weight::Kind kind = (Weight::Kind)(int)F.fmt, coarse = Weight::msb2_of(kind);
    GpuHalf::DecRouteCfg q{};
    q.layer = l, q.W = n, q.H = H, q.NE = NE, q.K = K, q.I = I, q.SI = SI, q.RI = RI;
    q.act = (int)mv.act, q.gcap = mv.gate_cap, q.ucap = mv.up_cap;
    q.renorm = true, q.sigmoid = true, q.sqrtsoftplus = true, q.route_scale = mv.route_scale, q.router_bias = mv.router_bias;
    resolve_layer(l, NL, ns, K).to_gpu(q, coarse != kind);
    q.exp_fmt = weight_fmt_id(kind), q.exp_fmt_coarse = weight_fmt_id(coarse), q.exp_gmul = 1.f;
    q.slab_base = P.slab, q.slab_bytes = P.slab_bytes, q.rec_bytes = P.rec, q.fused_gu = F.fused;
    q.gu_c = F.gu_c, q.gu_s = F.gu_s, q.gu_b = F.gu_b, q.up_c = F.up_c, q.up_s = F.up_s, q.up_b = F.up_b, q.dn_c = F.dn_c, q.dn_s = F.dn_s, q.dn_b = F.dn_b;
    q.slot_tab = tab.data(), q.rlog_f_off = rlog_f, q.x_h_off = x_h, q.y_f_off = blk_f, q.picked_out_off = ap[l].picked;
    q.scratch_off = ap[l].scratch, q.scratch_end = ap[l].scratch + route_s;
    q.sg = mv.sh_gate, q.su = mv.sh_up, q.sd = mv.sh_down;
    if (RI) q.rc_g = &g.rc_g, q.rc_u = &g.rc_u, q.rc_d = &g.rc_d;
    return G.dec_route_moe(q);
  };

  // ---- running
  std::vector<int> routed;  // the layers the open command buffer routes
  int held = -1;            // one whose experts moe_chunk_gpu_prepare pinned for the open command buffer
  double moe_ms = 0;
  auto fail = [&](const char* what, int l) {  // the GPU did not run a command buffer: the CPU computes this pass and the ones after it
    G.dec_cb_commit_wait();
    if (held >= 0) core->moe_chunk_gpu_finish(held, n, views[held], 0);
    core->chunk_named = false;
    gc_.ok = false;
    gc_.why = std::string("off since a pass did not complete: ") + what + (l < NL ? ", layer " + std::to_string(l) : "");
    fprintf(stderr, "dmeng: deepseek_v41's GPU decode is off (a pass did not complete)\n");
    return decline(gc_.why);
  };
  auto commit_cb = [&](int& miss) -> bool {  // runs what is encoded; miss: the layer it stopped at, -1
    miss = -1;
    core->pool->park();
    const bool ok = G.dec_cb_commit_wait();
    if (held >= 0) core->moe_chunk_gpu_finish(held, n, views[held], 0), held = -1;
    if (!ok) return false;
    if (routed.empty()) return true;
    miss = (int)G.dec_abort_flag() - 1;
    // layers per command buffer: what is encoded behind a miss is encoded again, so fewer while that is much
    if (miss < 0) gpu_win_ = std::min(NL, 2 * gpu_win_);
    else if (routed.back() - miss >= 4) gpu_win_ = std::max(4, gpu_win_ / 2);
    for (int l : routed) {
      if (miss >= 0 && l >= miss) break;
      const int32_t* pk = static_cast<const int32_t*>(G.dec_ptr(ap[l].picked));  // the picks computed, the released weights, the released picks
      core->moe_chunk_gpu_routed(l, n, views[l], pk + 2 * N * K, (const float*)(pk + N * K), pk, fp(ap[l].x_f));
    }
    routed.clear();
    return true;
  };
  auto moe_read = [&](int l) -> bool {  // layer l's experts from its router's logits: routed, read and pinned by the core
    const auto tm = clk::now();
    const MoeView& mv = views[l];
    const GpuConst::L& g = gc_.lw[l];
    const float* x[TMAX];
    float* y[TMAX];
    for (int i = 0; i < n; ++i) x[i] = fp(ap[l].x_f) + (size_t)i * H, y[i] = fp(blk_f) + (size_t)i * H;
    static thread_local std::vector<Core::MoeGpuExp> ce;
    static thread_local std::vector<GpuHalf::Exp> ge;
    static thread_local std::vector<float> rw, shw;
    bool bias = false;
    for (int i = 0; i < n; ++i) fp(rlog_f)[(size_t)i * (NE + 1) + NE] = 0.f;  // (the shared gate's place: there is none)
    if (!core->moe_chunk_gpu_prepare(l, n, fp(rlog_f), x, mv, ce, rw, shw, nullptr, bias, 0)) {  // no slots for the union: the CPU in parts
      if (verify) core->moe_chunk(l, n, x, y, mv);
      else core->moe_step(l, x[0], y[0], mv);
      moe_ms += ms_since(tm);
      return G.dec_cb_open();
    }
    held = l;
    ge.resize(ce.size());
    std::vector<const GpuHalf::Exp*> ep(ce.size());
    for (size_t q = 0; q < ce.size(); ++q) {
      ge[q].gate = ce[q].gate, ge[q].up = ce[q].up, ge[q].down = ce[q].down;
      ge[q].pos = ce[q].pos, ge[q].row = ce[q].row;
      ep[q] = &ge[q];
    }
    moe_ms += ms_since(tm);
    return G.dec_cb_open() && G.dec_moe(n, H, K, I, SI, (int)mv.act, mv.gate_cap, mv.up_cap, x_h, ep.data(), (int)ep.size(), mv.sh_gate, mv.sh_up, mv.sh_down,
                                        rw.data(), shw.data(), blk_f, moe_s, moe_s + moe_bytes, RI ? &g.rc_g : nullptr, RI ? &g.rc_u : nullptr,
                                        RI ? &g.rc_d : nullptr, RI);
  };

  if (gpu_win_ <= 0) gpu_win_ = NL;
  if (!G.dec_cb_open()) return fail("no command buffer", 0);
  for (int l = 0;; ++l) {
    bool run = l == NL, cpu_route = false;
    if (l < NL) {
      if (routed.empty() && held < 0) {  // (these give slots away: not while the open command buffer reads some)
        if (core->cache.budget_req.load(std::memory_order_relaxed) >= 0) core->cache.apply_budget();
        if (!core->cache.floor_keys.empty()) core->cache.expire_floors();
        if (core->cache.tier_due()) core->cache.tier_step();
      }
      if (!encode_pre(l)) return fail("encoding", l);
      if (route(l)) routed.push_back(l), run = (int)routed.size() >= gpu_win_ && l + 1 < NL;
      else run = cpu_route = true;
    } else if (need_hn) {
      mix(NL - 1, 1, true, gc_.fnorm, GPU_NONE, hn_f, hn_h);
      if (gpu_head) G.dec_mat(head, V, n, hn_h, lg_f, (uint32_t)V);
    }
    if (!run) continue;
    int at;
    if (!commit_cb(at)) return fail("command buffer", l);
    if (at < 0 && cpu_route) at = l;
    if (at >= 0) {  // layer `at` up to its router's logits is done: its experts, then on from behind it
      if (!moe_read(at)) return fail("experts read on a miss", at);
      l = at;
      continue;
    }
    if (l == NL) break;
    if (!G.dec_cb_open()) return fail("no command buffer", l);
  }
  core->t.bytes_res += gc_.bytes;

  // ---- the head
  const auto th = clk::now();
  const float* hn_ = fp(hn_f);
  if (NT) {
    std::vector<float>& d = verify ? ver.df_tap : df_tap_step;
    d.assign(fp(taps_f), fp(taps_f) + N * NT * H);
    for (int ti = 0; ti < NT; ++ti)
      if (df_taps[ti] < 0 || df_taps[ti] == NL - 1)
        for (int i = 0; i < n; ++i) std::memcpy(d.data() + ((size_t)i * NT + ti) * H, hn_ + (size_t)i * H, sizeof(float) * H);
  }
  if (verify) {
    if (need_hn) ver.fx.assign(hn_, hn_ + N * H);
    std::fill(ver.best, ver.best + TMAX, -1);
    ver.hb_last = 0;
  }
  if (want != Want::NONE) {
    if (gpu_head) {
      std::memcpy(verify ? ver.lg.data() : output.data(), fp(lg_f), (verify ? N : 1) * V * sizeof(float));
      core->t.bytes_res += (double)head.bytes();
      if (verify) ver.hb_last = (double)head.bytes(), ver.head_bytes += ver.hb_last;
      else head_in.assign(hn_, hn_ + H);
    } else if (!verify) {
      step_gh = nullptr;
      head_out(hn_, want);
    } else {
      span_alloc(n, n);
      Span& P = *sp;
      const XQ* xq[TMAX];
      const float* xf[TMAX];
      float* lo[TMAX];
      for (int i = 0; i < n; ++i) {
        xf[i] = ver.fx.data() + (size_t)i * H, lo[i] = ver.lg.data() + (size_t)i * V;
        P.xa[i].prep(xf[i], H);
        xq[i] = &P.xa[i].q;
      }
      if (use_sh) {
        const double b0 = sh.bytes;
        sh.run_n(*core->pool, xq, n, want == Want::GREEDY ? 1 : head_topk, lo, ver.best, nullptr);
        ver.head_bytes += sh.bytes - b0;
      } else {
        JobN jh{&head, n, xq, xf, lo, nullptr};
        double hb = 0;
        run_rows_n(*core->pool, &jh, 1, 64, ref, &hb);
        core->t.bytes_res += hb, ver.head_bytes += hb, ver.hb_last = hb;
      }
    }
  }
  if (EG) {
    std::copy(hist.end() - EG, hist.end(), s.history.begin());
    if (verify) std::copy(hist.begin(), hist.end(), ver.hist.begin());
  }
  s.cand_of = nullptr;
  s.pos += n;
  if (verify) core->chunk_end(n), n_chunks++;
  else core->token_end();
  if (prof)
    fprintf(stderr, "[ds gpu_pass n=%d] total=%.2fms cbs=%ld cb_wall=%.2fms cb_gpu=%.2fms moe_read=%.2fms head=%.2fms\n", n, ms_since(pt0), G.dec_cbs,
            G.dec_wall_ms, G.dec_gpu_ms, moe_ms, ms_since(th));
  return true;
}

// ----------------------------------------------------------------------------------------------- verify and commit
const float* Flash::logits_at(int i) const { return ver.n>0 && i>=0 && i<ver.n ? ver.lg.data()+size_t(i)*mi.vocab : nullptr; }
bool Flash::verify(State& st,const int32_t* ids,int n,Want want) {
  auto& s=static_cast<Sequence&>(st);
  if(n<1 || n>TMAX || (core->force && s.pos<core->force_n) || s.pos+n>s.ctx) return false;
  for(int i=0;i<n;++i) if(ids[i]<0 || ids[i]>=mi.vocab) return false;
  greedy_=-1;
  const int G=std::max(0,ng-1);
  if(ver.lg.size()!=size_t(TMAX)*mi.vocab) ver.lg.assign(size_t(TMAX)*mi.vocab,0.f);
  if(ver.hist.size()!=size_t(TMAX+1)*G) ver.hist.assign(size_t(TMAX+1)*G,0);
  if(ver.embs.size()!=size_t(TMAX)*H) ver.embs.assign(size_t(TMAX)*H,0.f);
  ver.want=want; ver.pos0=s.pos; ver.n=0; ver.live=false;
  const double r0=core->t.bytes_res;
  const GpuCbScope gpu_cbs(gpu_stats,gpu);
  if(!gpu_stats.gpu_decode_wanted(gpu_decode,core->ns.on,H) || !gpu_stats.gpu_count(gpu_pass(s,ids,n,want,true))) {
    const bool prev_fast=pf_fast;
    bool fast=po.fast && core->ns.on && !ref && n>=16;
    if(fast && !gpu.half()) {
      bool handled=false; std::string e;
      if(!prefill_option("prefill_fast","1",po,gpu,R.base,R.size,core,handled,e)) fast=false;
      else fast=gpu.half()!=nullptr;
    }
    pf_fast=fast;
    span_run(s,ids,n,n,false,true,nullptr,nullptr,nullptr,nullptr,0,n);
    pf_fast=prev_fast;
  }
  ver.res_bytes+=core->t.bytes_res-r0-ver.hb_last;  // the resident matrices' bytes (the head's apart)
  ver.n=n; ver.live=true;
  ver.passes++; ver.positions+=n;
  return true;
}
// Keep the first a positions of the last verify pass: the state after them is pos0 + a, the Engram history after
// position a - 1 and the core's clock moved by a (the KV slots of the rolled-back positions lie at or past pos: unread
// until a later position writes them again); the logits, the screened argmax and the routers' `emb` are position a - 1's
void Flash::commit(State& st,int a) {
  auto& s=static_cast<Sequence&>(st);
  if(!ver.live) return;
  ver.live=false;
  const int n=ver.n, G=std::max(0,ng-1);
  a=std::max(1,std::min(a,n));
  if(a<n) {
    s.pos=ver.pos0+a;
    if(G>0) std::copy(ver.hist.begin()+size_t(a)*G,ver.hist.begin()+size_t(a+1)*G,s.history.begin());
    core->tok_clock-=n-a;
    std::memcpy(emb.data(),ver.embs.data()+size_t(a-1)*H,sizeof(float)*H);
    s.cand_of=nullptr;
    ver.rollbacks++;
  }
  std::memcpy(output.data(),ver.lg.data()+size_t(a-1)*mi.vocab,sizeof(float)*mi.vocab);
  greedy_=fast_head?ver.best[a-1]:-1;
  core->chunk_commit(a);
}

// ------------------------------------------------------------------------------------------- options and statistics
bool Flash::set_option(const std::string& name,const std::string& value,std::string& err) {
  if(name=="sticky_gates") {
    if(!core) return (err="sticky_gates: bind the model first"),false;
    if(!core->ns.on) return (err="sticky_gates: only allowed in fast/approx mode"),false;
    if(!sticky_gates.load(value,err)) return false;
    int n_moe=0;
    for(int l=0;l<NL;l++) if(layers[l].router.kind!=Weight::NONE) n_moe++;
    if(sticky_gates.layers!=n_moe) {
      err="sticky_gates: expected "+std::to_string(n_moe)+" MoE layers, got "+std::to_string(sticky_gates.layers);
      return false;
    }
    int idx=0;
    if(sticky_gates.has_cache_bias) {
      if(sticky_gates.experts!=core->NE) {
        err="sticky_gates: expected "+std::to_string(core->NE)+" experts, got "+std::to_string(sticky_gates.experts);
        return false;
      }
      core->sticky_cache_bias.assign((size_t)NL*(size_t)core->NE, 0.f);
    }
    for(int l=0;l<NL;l++) {
      if(layers[l].router.kind!=Weight::NONE) {
        if(!sticky_gates.apply(idx,layers[l].router,err)) return false;
        if(sticky_gates.has_cache_bias)
          std::memcpy(core->sticky_cache_bias.data()+(size_t)l*(size_t)core->NE,
                      sticky_gates.cache_bias_f32.data()+(size_t)idx*(size_t)core->NE, (size_t)core->NE*sizeof(float));
        idx++;
      }
    }
    if(sticky_gates.has_cache_bias) core->sticky_cache_bias_on=true;
    return true;
  }
  if(name=="fast_head") {  // 1: the screened head (greedy, and top-k with head_topk)
    if(std::stoi(value)<=0 || fast_head) return true;
    if(!core) return (err="fast_head: bind the model first"),false;
    if(prec!=Prec::I16 || ref) return (err="fast_head: needs I16 activations"),false;
    if(res_mem==Mem::FILE) return (err="fast_head: the resident weights must be loaded (not mapped) to split the head"),false;
    if(head.kind!=Weight::AFF8) return (err="fast_head: needs an 8-bit head"),false;
    if(head.cols%XB) return (err="fast_head: the head's inputs must be whole 64-blocks"),false;
    if(!sh.build(*core->pool,head,mi.vocab,mi.vocab_out,err)) return false;
    fast_head=true;
    return true;
  }
  if(name=="head_topk") return (head_topk=std::min(std::stoi(value),ScreenHead::KMAX)),true;  // Want::TOPK's k
  if(name=="run_ahead") {  // > 0: run ahead one layer while a step waits on reads
    if(!core) return (err="run_ahead: bind the model first"),false;
    const int k=std::stoi(value);
    if(k<=0) return (core->run_ahead=nullptr),true;
    if(k>16) return (err="run_ahead: at most 16"),false;
    core->run_ahead=[this](int step,const float* yp,int32_t* pk,int maxk) { return run_ahead_step(step,yp,pk,maxk); };
    return true;
  }
  if (name == "gpu_decode") {
    const int v = std::stoi(value);
    return (gpu_decode = v < 0 ? -1 : (v != 0 ? 1 : 0)), true;
  }
  if((name=="prefill_batched_always" && std::stoi(value)==0) || (name=="prefill_record" && value.empty())) return true;  // off
  if(name=="prefill_batched_always" || name=="prefill_record")  // refused, not ignored
    return (err=name+": not implemented for deepseek_v41's prefill"),false;
  bool handled=false;  // the shared prefill_* options (dmeng/prefill.h)
  const bool ok=prefill_option(name,value,po,gpu,R.base,R.size,core,handled,err);
  if(handled) return ok;
  if(!core) return (err="unknown option "+name+" (or bind the model first)"),false;
  return core->set_option(name,value,err);  // the engine's own options (Core::set_option)
}
std::string Flash::stats_json(int) const {  // the screened head's and the verify passes' statistics
  std::ostringstream o;
  o<<"{\"gpu_decode\":"<<gpu_stats.gpu_decode_json();
  if(fast_head) {
    const double n=std::max(1.0,sh.n_calls);
    o<<",\"fast_head\":{\"candidates_per_token\":"<<sh.n_cand/n<<",\"coarse_ms\":"<<sh.ms_coarse/n<<",\"exact_ms\":"<<sh.ms_exact/n<<"}";
  }
  if(ver.passes>0) {
    const double p=ver.passes;
    o<<",\"verify\":{\"steps\":"<<ver.passes<<",\"positions\":"<<ver.positions<<",\"rollbacks\":"<<ver.rollbacks
     <<",\"mb_per_pass\":{\"resident\":"<<ver.res_bytes/1e6/p<<",\"head\":"<<ver.head_bytes/1e6/p<<",\"touched\":"
     <<(ver.res_bytes+ver.head_bytes)/1e6/p<<"}}";
  }
  o<<"}";
  return o.str();
}
void Flash::reset_stats() {
  sh.reset_stats();
  gpu_stats.gpu_decode_reset();
  ver.passes=ver.positions=ver.rollbacks=ver.res_bytes=ver.head_bytes=0;
}
int Flash::run_ahead_step(int l,const float* ypart,int32_t* picks,int maxk) {
  const int l1=l+1;
  if(l1>=NL || !ra_hist || maxk<=0 || core->ra_stopped()) return 0;
  if((int)ra_h.size()!=4*H) { ra_h.resize(4*H); ra_xv.resize(H); ra_lg.resize(mi.experts); }
  hc_post(h.data(),ypart,ra_post,ra_comb,ra_h.data());
  const Layer& w1=layers[l1];
  if(w1.table) {
    const int ek=std::max(1,(ng-1)*nh*ed);
    if((int)ra_er.size()<ek) ra_er.resize(ek), ra_ek.resize(5*H);
    engram_rows(w1,ra_tok,ra_hist,ra_er.data());
    { Job j{&w1.ekv,&xb.q,ra_er.data(),ra_ek.data()}; rows(&j,1,32,ra_er.data(),(ng-1)*nh*ed); }
    engram_gate(w1,ra_h.data(),ra_ek.data());
    if(core->ra_stopped()) return 0;
  }
  float z1[24],pre1[4],post1[4],comb1[16];
  std::memcpy(pre1,ra_next,sizeof(pre1));
  // skip attention core on run-ahead (compute mHC mixes to reach layer l+1's MoE input fast without mutating KV/cache)
  { Job j{&w1.hc[0],&xb.q,ra_h.data(),z1}; rows(&j,1,8,ra_h.data(),4*H); }
  hc_finish(w1,0,ra_h.data(),z1,pre1,post1,comb1);
  if(core->ra_stopped()) return 0;
  { Job j{&w1.hc[1],&xb.q,ra_h.data(),z1}; rows(&j,1,8,ra_h.data(),4*H); }
  hc_finish(w1,1,ra_h.data(),z1,pre1,post1,comb1);
  hc_pre(ra_h.data(),pre1,ra_xv.data()); rms(ra_xv.data(),w1.norm[1],H,eps);
  { Job j{&w1.router,&xb.q,ra_xv.data(),ra_lg.data()}; rows(&j,1,16,ra_xv.data(),H); }
  const int NE=w1.router.rows;
  for(int e=0;e<NE;++e) {
    const float x=ra_lg[e];
    const float sp=x>20.f?x:std::log1pf(std::exp(x));
    ra_lg[e]=std::sqrt(std::max(sp,0.f))+(w1.bias?w1.bias[e]:0.f);
  }
  const int m=std::min(maxk,NE);
  std::vector<int> idx(NE); std::iota(idx.begin(),idx.end(),0);
  std::partial_sort(idx.begin(),idx.begin()+m,idx.end(),[&](int a,int b) { return ra_lg[a]>ra_lg[b]; });
  for(int i=0;i<m;++i) picks[i]=idx[i];
  return m;
}
}  // namespace dm::deepseek_v41

namespace dm {
std::unique_ptr<Model> make_deepseek_v41() { return std::make_unique<deepseek_v41::Flash>(); }
}
