#!/usr/bin/env bash
# Builds the phone app without Gradle: aapt2, javac, d8, zipalign and apksigner, nothing else.
#   ANDROID_TOOLS     the build-tools folder (35.0.0)
#   ANDROID_PLATFORM  the platform folder that holds android.jar (android-35)
#   OO_PHONE_KEY      the keystore (alias "phone"); OO_PHONE_KEY_PASS the file that holds its password
# Usage: build.sh OUT.apk     Neither the key nor its password is ever part of the tree.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="$(realpath -m "${1:?the file to write}")"
: "${ANDROID_TOOLS:?}" "${ANDROID_PLATFORM:?}" "${OO_PHONE_KEY:?}" "${OO_PHONE_KEY_PASS:?}"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
mkdir "$work/classes" "$work/dex" "$work/gen"
"$ANDROID_TOOLS/aapt2" compile --dir "$here/res" -o "$work/res.zip"
"$ANDROID_TOOLS/aapt2" link -I "$ANDROID_PLATFORM/android.jar" --manifest "$here/AndroidManifest.xml" \
    --min-sdk-version 26 --target-sdk-version 34 --version-code 1 --version-name 0.1 \
    --java "$work/gen" -o "$work/bare.apk" "$work/res.zip"
find "$here/src" "$work/gen" -name '*.java' -print0 | xargs -0 javac -Xlint:all,-deprecation,-options --release 17 \
    -cp "$ANDROID_PLATFORM/android.jar" -d "$work/classes"
find "$work/classes" -name '*.class' -print0 | xargs -0 "$ANDROID_TOOLS/d8" --release --min-api 26 \
    --lib "$ANDROID_PLATFORM/android.jar" --output "$work/dex"
(cd "$work/dex" && zip -q -X "$work/bare.apk" classes.dex)
"$ANDROID_TOOLS/zipalign" -f 4 "$work/bare.apk" "$work/aligned.apk"
"$ANDROID_TOOLS/apksigner" sign --ks "$OO_PHONE_KEY" --ks-key-alias phone --ks-pass "file:$OO_PHONE_KEY_PASS" \
    --out "$out" "$work/aligned.apk"
"$ANDROID_TOOLS/apksigner" verify --min-sdk-version 26 "$out"
echo "$out"
