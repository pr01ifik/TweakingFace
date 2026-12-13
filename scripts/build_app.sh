#!/bin/bash
# Builds build/TweakingFace.app (release, ad-hoc signed).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
APP_DIR="$ROOT/app"
OUT="$ROOT/build/TweakingFace.app"

"$ROOT/scripts/check_l10n.sh"

echo "==> swift build -c release"
( cd "$APP_DIR" && swift build -c release )
BIN="$(cd "$APP_DIR" && swift build -c release --show-bin-path)/TweakingFace"

echo "==> Assembling $OUT"
rm -rf "$OUT"
mkdir -p "$OUT/Contents/MacOS" "$OUT/Contents/Resources"
cp "$BIN" "$OUT/Contents/MacOS/TweakingFace"

cat > "$OUT/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleExecutable</key><string>TweakingFace</string>
  <key>CFBundleIdentifier</key><string>com.tweakingface.app</string>
  <key>CFBundleName</key><string>TweakingFace</string>
  <key>CFBundleDisplayName</key><string>TweakingFace</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>1.0.0</string>
  <key>CFBundleVersion</key><string>1</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundleDevelopmentRegion</key><string>en</string>
  <key>CFBundleLocalizations</key>
  <array><string>en</string><string>fr</string><string>es</string></array>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.developer-tools</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSPrincipalClass</key><string>NSApplication</string>
</dict>
</plist>
PLIST

for lang in en fr es; do
  mkdir -p "$OUT/Contents/Resources/$lang.lproj"
  cp "$APP_DIR/Resources/$lang.lproj/Localizable.strings" "$OUT/Contents/Resources/$lang.lproj/"
done

ICON="$ROOT/assets/icon/AppIcon.icns"
if [ -f "$ICON" ]; then
  cp "$ICON" "$OUT/Contents/Resources/AppIcon.icns"
else
  echo "WARNING: $ICON not found, building without a custom icon" >&2
fi

if [ -d "$ROOT/engine" ]; then
  echo "==> Copying engine"
  rsync -a --delete \
    --exclude '.venv' --exclude '__pycache__' --exclude '.pytest_cache' --exclude 'tests' \
    --exclude '*.pyc' --exclude '.DS_Store' \
    "$ROOT/engine/" "$OUT/Contents/Resources/engine/"
else
  echo "WARNING: engine/ not found, the app will rely on a user-provided engine path" >&2
fi

echo "==> Ad-hoc codesign"
codesign --force --deep -s - "$OUT"
codesign --verify --deep "$OUT" && echo "Signature OK"
echo "Built: $OUT"
