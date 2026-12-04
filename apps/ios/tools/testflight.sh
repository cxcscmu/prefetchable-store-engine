#!/bin/bash
# Archive the iPhone app and upload it to App Store Connect, where it appears in TestFlight.
#
# Needs: a paid Apple Developer Program team in Config/Local.xcconfig (DEVELOPMENT_TEAM), an app record in App Store
# Connect with the same bundle identifier, and the team's Apple ID signed in under Xcode › Settings › Accounts.
#
#   apps/ios/tools/testflight.sh             archive, then upload
#   UPLOAD=0 apps/ios/tools/testflight.sh    archive, then export the .ipa into apps/ios/build/testflight/ only
#   ARCHIVE_ONLY=1 apps/ios/tools/testflight.sh   archive only (works with a free Apple ID too)
#
# The build number is the date and time (yymmdd.HHMM), so each run is higher than the one before.
set -euo pipefail
cd "$(dirname "$0")/.."

OUT="$PWD/build/testflight"
BUILD_NUMBER="${BUILD_NUMBER:-$(date +%y%m%d.%H%M)}"
ARCHIVE="$OUT/MovedStore-$BUILD_NUMBER.xcarchive"

setting() {
  xcodebuild -project MovedStore.xcodeproj -target MovedStore -configuration Release -showBuildSettings 2>/dev/null |
    awk -F' = ' -v k="$1" '$1 ~ "^ *"k"$" {print $2; exit}'
}
TEAM=$(setting DEVELOPMENT_TEAM)
VERSION=$(setting MARKETING_VERSION)
BUNDLE_ID=$(setting PRODUCT_BUNDLE_IDENTIFIER)
if [ -z "$TEAM" ]; then
  echo "No DEVELOPMENT_TEAM. Copy Config/Local.example.xcconfig to Config/Local.xcconfig and set it." >&2
  exit 1
fi
echo "Archiving $BUNDLE_ID $VERSION ($BUILD_NUMBER)"

mkdir -p "$OUT"
xcodebuild -project MovedStore.xcodeproj -scheme MovedStore -configuration Release \
  -destination 'generic/platform=iOS' -archivePath "$ARCHIVE" \
  CURRENT_PROJECT_VERSION="$BUILD_NUMBER" -allowProvisioningUpdates archive

if [ "${ARCHIVE_ONLY:-0}" = 1 ]; then
  echo "Archive: $ARCHIVE"
  exit 0
fi

DEST=upload
[ "${UPLOAD:-1}" = 0 ] && DEST=export
cat > "$OUT/ExportOptions.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>method</key>
	<string>app-store-connect</string>
	<key>destination</key>
	<string>$DEST</string>
	<key>teamID</key>
	<string>$TEAM</string>
	<key>signingStyle</key>
	<string>automatic</string>
	<key>manageAppVersionAndBuildNumber</key>
	<false/>
	<key>uploadSymbols</key>
	<true/>
</dict>
</plist>
PLIST
xcodebuild -exportArchive -archivePath "$ARCHIVE" -exportOptionsPlist "$OUT/ExportOptions.plist" \
  -exportPath "$OUT" -allowProvisioningUpdates

if [ "$DEST" = upload ]; then
  echo "Uploaded $VERSION ($BUILD_NUMBER). App Store Connect processes it for a few minutes before TestFlight shows it."
else
  echo "Exported: $OUT"
fi
echo "To find this build's source later, tag the commit: git tag testflight/$VERSION-$BUILD_NUMBER"
