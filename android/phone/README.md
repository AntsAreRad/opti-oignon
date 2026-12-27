# Opti-Oignon on a phone

A window on the interface your computer serves. The models, the chats and the
files stay on the computer; the app keeps the computer's address, and the
page's own cookies and settings. It needs Android 8 or later.

## Build

`build.sh OUT.apk` needs a JDK, the Android build-tools and one platform; the
variables it reads are listed at its top. It does not use Gradle, and the
signing key stays outside the tree.

## Reach your computer

Over a cable, with USB debugging on, the phone's own `localhost` can be the
computer's:

    adb reverse tcp:8001 tcp:8001

Then open `localhost:8001` in the app. Any other address must be `https`, with
a certificate the phone trusts, and be a name `api.hosts` of `security.yaml`
lists. Anyone who can reach that address can use the application as you do
while it runs for a single user without a sign-in: turn the sign-in on first.
