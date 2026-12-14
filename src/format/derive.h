// Derived engine files (FORMAT.md section 6), made in C++ from the shipped parts:
//   resident_q8   the engine's resident file (DMENGRES1) from resident.safetensors: 8-bit matrices by the family's rule
//                 (quant.h), every other tensor as today's Python converters write it (python/derive/qwen3_5_moe.py
//                 `resident()` for qwen3_5_moe, python/derive/inkling2_loop.py --bits 8 for inkling2_loop)
//   router .dmr   the engine's router file from routers/<id>.safetensors (python/derive/qwen3_5_moe.py `router()` / inkling2_loop_routers.py)
// Both are meant to be byte-identical to the files the Python converters write today.
#pragma once
#include <string>
#include <vector>

#include "manifest.h"
#include "quant.h"

namespace ms {

struct DeriveStats {
  QStats q;
  int matrices = 0, tensors = 0;
  int calibrated = 0;  // matrices taken from a calibrated export (calibrated != "")
  double seconds = 0;
};

// bits 8: resident_q8 (the default); bits 4 (qwen3_5_moe, inkling2_loop, qwen4_exp / qwen4_moe): resident_q4, the same matrices by the same rule at 4 bits
// (NAME.q4 / .s / .b), everything the 8-bit file keeps exact kept exactly as there.
// calibrated (bits 4, qwen3_5_moe, inkling2_loop, qwen4_exp / qwen4_moe): a calibrated 4-bit export (the trainer's q36_q4c_export.py or ink_q4c_export.py: per matrix BASE.codes u8
// [R, C/2] two per byte with element 2j in the low nibble, BASE.scales / BASE.biases f16 [R, C/64], BASE.shape i64 [R, C];
// BASE = the release key without ".weight"): every 4-bit matrix's codes / scales / biases are copied from it as stored
// (no re-quantisation); every other tensor is derived exactly as for resident_q4. Every matrix of the export must be used.
// mixed (bits 4): resident_q4m, the mixed file: the matrices the manifest's resident.mixed_rule names (keep_8bit) at 8
// bits exactly as in resident_q8 (NAME.q / .s / .b), every other matrix at 4 bits as in resident_q4 (with a calibrated
// export, its codes for those; its entries for the kept matrices are left unused); adds cfg resident_keep_8bit.
bool derive_resident(const Manifest& m, const std::string& out_path, DeriveStats& st, std::string& err, int bits = 8,
                     const std::string& calibrated = "", bool mixed = false);
// resident_q4m from two engine files of the same model (where resident.safetensors is absent): the 8-bit file
// (resident_q8) and the 4-bit one (resident_q4, plain or calibrated), by the manifest's resident.mixed_rule. Every tensor
// the two files hold in common must be byte-identical; the result is byte-identical to derive_resident(..., 4,
// calibrated, true) when the 4-bit file was made by the same quantiser (or from the same calibrated export).
bool derive_resident_mixed(const Manifest& m, const std::string& q8_path, const std::string& q4_path, const std::string& out_path,
                           DeriveStats& st, std::string& err);
// The manifest's resident.mixed_rule: the matrix-name suffixes kept at 8 bits (keep_8bit, non-empty), false (err) when
// the manifest declares none
bool mixed_rule(const Manifest& m, std::vector<std::string>& keep, std::string& err);
// whether a matrix of the in-memory file (its name without .q / .q4: "12.o", "3.ahc_d", "head") is one the rule keeps at
// 8 bits: the name equals an entry, or ends with "." and an entry
bool keep_8bit(const std::vector<std::string>& keep, const std::string& name);
// Qwen4's MTP layer as the draft head's engine file (derive.cpp derive_mtp: mtp.safetensors, dense matrices by q8_rule,
// the layer's experts 4-bit affine in memory); derived id mtp_q8
bool derive_mtp(const Manifest& m, const std::string& out_path, DeriveStats& st, std::string& err);
// family: the router file's family (its metadata); bits 8 or 4; split: q36 only (pre_e / pre_p)
bool derive_router(const std::string& router_safetensors, const std::string& out_path, int bits, bool split,
                   DeriveStats& st, std::string& err);

}  // namespace ms
