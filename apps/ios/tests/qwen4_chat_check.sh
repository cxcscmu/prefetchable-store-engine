#!/bin/bash
# The app's Qwen4-35B-A3B chat front end (TextCodec, Qwen4Chat) against the Python reference ids in qwen4_chat_fixture.json
# (regenerate with qwen4_chat_fixture.py FOLDER). Builds a small Swift package of the app's text files and
# qwen4_chat_check.swift with swift-transformers at the app's pinned versions (the project's Package.resolved), and runs it
# on FOLDER's files laid out as the store's top level: tokenizer.json and chat_template.jinja of tokenizer-compat/ (the
# converter copies them up), the release's own tokenizer_config.json and generation_config.json.
#
#   bash apps/ios/tests/qwen4_chat_check.sh FOLDER     (FOLDER: the release's small files, tokenizer-compat/ included)
#   BUILD  the package's folder (default apps/ios/build/qwen4_chat_check); JOBS  swift build -j
set -euo pipefail

D=${1:-${QWEN4_MODEL_DIR:-}}
if [[ -z "$D" ]]; then
  echo "usage: $0 FOLDER (or set QWEN4_MODEL_DIR to the Qwen4 release’s small files)" >&2
  exit 2
fi
D=$(cd "$D" && pwd)
cd "$(dirname "$0")"
for f in tokenizer-compat/tokenizer.json tokenizer-compat/chat_template.jinja tokenizer_config.json generation_config.json; do
  [[ -f "$D/$f" ]] || { echo "missing Qwen4 fixture input: $D/$f" >&2; exit 2; }
done
B=${BUILD:-$PWD/../build/qwen4_chat_check}
S=$B/pkg/Sources/qwen4_chat_check
mkdir -p "$S" "$B/top"
for f in TextCodec ChatTemplate InklingChatTemplate Qwen4ChatTemplate SamplingParams Tools; do cp ../MovedStore/$f.swift "$S/"; done
cp qwen4_chat_check.swift "$S/main.swift"
cp ../MovedStore.xcodeproj/project.xcworkspace/xcshareddata/swiftpm/Package.resolved "$B/pkg/"
cat > "$B/pkg/Package.swift" <<'EOF'
// swift-tools-version: 5.9
import PackageDescription

let package = Package(
  name: "qwen4_chat_check",
  platforms: [.macOS(.v14)],
  dependencies: [.package(url: "https://github.com/huggingface/swift-transformers", exact: "1.4.0")],
  targets: [.executableTarget(name: "qwen4_chat_check", dependencies: [.product(name: "Tokenizers", package: "swift-transformers")])]
)
EOF
for f in tokenizer.json chat_template.jinja; do ln -sf "$D/tokenizer-compat/$f" "$B/top/$f"; done
for f in tokenizer_config.json generation_config.json; do ln -sf "$D/$f" "$B/top/$f"; done
echo '{"format": "moved-store", "family": "qwen4_moe"}' > "$B/top/moved-store.json"
if ! swift build --package-path "$B/pkg" -c release ${JOBS:+-j $JOBS} > "$B/build.log" 2>&1; then
  grep -E "error:" "$B/build.log" | head -20; echo "build failed (see $B/build.log)"; exit 1
fi
"$B/pkg/.build/release/qwen4_chat_check" "$B/top" "$PWD/qwen4_chat_fixture.json"
