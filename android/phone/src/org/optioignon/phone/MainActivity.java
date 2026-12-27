package org.optioignon.phone;

import android.Manifest;
import android.app.Activity;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.ApplicationInfo;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.graphics.Typeface;
import android.net.Uri;
import android.os.Bundle;
import android.text.InputType;
import android.util.Base64;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.inputmethod.EditorInfo;
import android.webkit.CookieManager;
import android.webkit.PermissionRequest;
import android.webkit.RenderProcessGoneDetail;
import android.webkit.ValueCallback;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceError;
import android.webkit.WebResourceRequest;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.Button;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;
import java.io.IOException;
import java.io.OutputStream;
import org.json.JSONException;
import org.json.JSONObject;

/** Opti-Oignon on a phone: the interface the computer serves, in a window of its own. The models, the chats and every
 *  file stay on the computer; this app keeps its address and the page's own cookies and settings. */
public final class MainActivity extends Activity {
    private static final int PICK = 1;
    private static final int SAVE = 2;
    private static final int MICROPHONE = 3;
    private static final String FIRST = "localhost:8001";
    /** Keeps the last files the page made, for the time a download needs: the page forgets each at once. */
    private static final String KEEP =
            "(function(){if(window.__ooFiles)return;var kept=window.__ooFiles=new Map();var make=URL.createObjectURL;"
            + "URL.createObjectURL=function(thing){var url=make.call(URL,thing);if(thing instanceof Blob){"
            + "kept.set(url,thing);if(kept.size>4)kept.delete(kept.keys().next().value);}return url;};"
            + "document.addEventListener('click',function(event){var link=event.target&&event.target.closest&&"
            + "event.target.closest('a[download]');if(link)window.__ooName=link.download;},true);"
            + "var click=HTMLAnchorElement.prototype.click;HTMLAnchorElement.prototype.click=function(){"
            + "if(this.hasAttribute('download'))window.__ooName=this.download;return click.call(this);};})()";

    private FrameLayout frame;
    private WebView page;
    private String origin;
    private ValueCallback<Uri[]> picking;
    private PermissionRequest listening;
    private byte[] saving;

    @Override
    protected void onCreate(Bundle state) {
        super.onCreate(state);
        frame = new FrameLayout(this);
        setContentView(frame);
        origin = Address.of(kept().getString("address", null));
        if (origin == null) ask(null);
        else open(state);
    }

    private SharedPreferences kept() {
        return getSharedPreferences("shell", MODE_PRIVATE);
    }

    // -- The page ------------------------------------------------------------------------------------------------

    private void open(Bundle state) {
        close();
        frame.removeAllViews();
        page = new WebView(this);
        page.setBackgroundColor(getColor(R.color.ground));
        WebSettings settings = page.getSettings();
        settings.setJavaScriptEnabled(true);
        settings.setDomStorageEnabled(true);
        settings.setAllowFileAccess(false);
        settings.setAllowContentAccess(false);
        settings.setGeolocationEnabled(false);
        settings.setMixedContentMode(WebSettings.MIXED_CONTENT_NEVER_ALLOW);
        CookieManager.getInstance().setAcceptThirdPartyCookies(page, false);
        if ((getApplicationInfo().flags & ApplicationInfo.FLAG_DEBUGGABLE) != 0) {
            WebView.setWebContentsDebuggingEnabled(true);
        }
        page.setWebViewClient(new Pages());
        page.setWebChromeClient(new Asks());
        page.setDownloadListener((url, agent, disposition, type, length) -> download(url, type));
        frame.addView(page, new FrameLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.MATCH_PARENT));
        if (state == null || page.restoreState(state) == null) page.loadUrl(origin + "/");
    }

    private void close() {
        if (page == null) return;
        frame.removeView(page);
        page.destroy();
        page = null;
    }

    private void leave(Uri link) {
        String scheme = link.getScheme();
        if (!"https".equals(scheme) && !"http".equals(scheme) && !"mailto".equals(scheme)) return;
        try {
            startActivity(new Intent(Intent.ACTION_VIEW, link).addCategory(Intent.CATEGORY_BROWSABLE));
        } catch (ActivityNotFoundException none) {
            say("No app on this phone opens that link.");
        }
    }

    private final class Pages extends WebViewClient {
        @Override
        public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
            if (!request.isForMainFrame() || Address.owns(origin, request.getUrl().toString())) return false;
            if (request.hasGesture()) leave(request.getUrl());
            return true;
        }

        @Override
        public void onPageStarted(WebView view, String url, android.graphics.Bitmap icon) {
            if (Address.owns(origin, url)) view.evaluateJavascript(KEEP, null);
        }

        @Override
        public void onPageFinished(WebView view, String url) {
            if (!Address.owns(origin, url)) return;
            view.evaluateJavascript(KEEP, null);
            paint();
        }

        @Override
        public void doUpdateVisitedHistory(WebView view, String url, boolean again) {
            paint();
        }

        @Override
        public void onReceivedError(WebView view, WebResourceRequest request, WebResourceError error) {
            if (request.isForMainFrame()) view.post(() -> ask("No answer from " + origin + "."));
        }

        @Override
        public boolean onRenderProcessGone(WebView view, RenderProcessGoneDetail detail) {
            if (view == page) open(null);
            return true;
        }
    }

    /** The bars take the page's own ground, which its theme chooses. */
    private void paint() {
        if (page == null) return;
        page.evaluateJavascript("(document.querySelector('meta[name=theme-color]')||{}).content||''", said -> {
            String text = said == null ? "" : said.replace("\"", "");
            if (!text.matches("#[0-9A-Fa-f]{6}")) return;
            int ground = Color.parseColor(text);
            getWindow().setStatusBarColor(ground);
            getWindow().setNavigationBarColor(ground);
            int light = View.SYSTEM_UI_FLAG_LIGHT_STATUS_BAR | View.SYSTEM_UI_FLAG_LIGHT_NAVIGATION_BAR;
            getWindow().getDecorView().setSystemUiVisibility(Color.luminance(ground) > 0.4f ? light : 0);
        });
    }

    // -- What the page asks of the phone ---------------------------------------------------------------------------

    private final class Asks extends WebChromeClient {
        @Override
        public boolean onShowFileChooser(WebView view, ValueCallback<Uri[]> answer, FileChooserParams wanted) {
            if (picking != null) picking.onReceiveValue(null);
            picking = answer;
            Intent pick = new Intent(Intent.ACTION_GET_CONTENT).addCategory(Intent.CATEGORY_OPENABLE).setType("*/*");
            pick.putExtra(Intent.EXTRA_ALLOW_MULTIPLE,
                    wanted.getMode() == FileChooserParams.MODE_OPEN_MULTIPLE);
            try {
                startActivityForResult(pick, PICK);
            } catch (ActivityNotFoundException none) {
                picking = null;
                say("No app on this phone picks files.");
                return false;
            }
            return true;
        }

        @Override
        public void onPermissionRequest(PermissionRequest request) {
            String[] wanted = request.getResources();
            boolean sound = wanted.length == 1 && PermissionRequest.RESOURCE_AUDIO_CAPTURE.equals(wanted[0]);
            if (!sound || !Address.owns(origin, request.getOrigin().toString())) {
                request.deny();
            } else if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
                request.grant(wanted);
            } else {
                if (listening != null) listening.deny();
                listening = request;
                requestPermissions(new String[] {Manifest.permission.RECORD_AUDIO}, MICROPHONE);
            }
        }
    }

    @Override
    public void onRequestPermissionsResult(int code, String[] names, int[] answers) {
        if (code != MICROPHONE || listening == null) return;
        boolean yes = answers.length == 1 && answers[0] == PackageManager.PERMISSION_GRANTED;
        if (yes) listening.grant(new String[] {PermissionRequest.RESOURCE_AUDIO_CAPTURE});
        else listening.deny();
        listening = null;
    }

    // -- Downloads: a file the page made, or one the computer serves ------------------------------------------------

    private void download(String url, String type) {
        if (page == null) return;
        boolean made = url.startsWith("blob:") || url.startsWith("data:");
        if (!made && !Address.owns(origin, url)) {
            leave(Uri.parse(url));
            return;
        }
        String from = JSONObject.quote(url);
        page.evaluateJavascript("(function(){window.__ooSaved=null;var url=" + from + ";var kept=window.__ooFiles&&"
                + "window.__ooFiles.get(url);var name=window.__ooName||'';window.__ooName='';"
                + "(kept?Promise.resolve(kept):fetch(url,{credentials:'same-origin'}).then(function(answer){"
                + "if(!answer.ok)throw new Error();var said=/filename=\"?([^\";]+)/.exec("
                + "answer.headers.get('content-disposition')||'');if(!name&&said)name=said[1];return answer.blob();}))"
                + ".then(function(file){if(file.size>67108864)throw new Error();var reader=new FileReader();"
                + "reader.onload=function(){window.__ooSaved={name:name,type:file.type,"
                + "data:String(reader.result).split(',')[1]||''};};"
                + "reader.onerror=function(){window.__ooSaved={};};reader.readAsDataURL(file);})"
                + ".catch(function(){window.__ooSaved={};});})()", nothing -> collect(type, 0));
    }

    private void collect(String type, int turn) {
        if (page == null) return;
        page.evaluateJavascript("(function(){var saved=window.__ooSaved;if(saved)window.__ooSaved=null;return saved;})()",
                said -> {
                    if (said == null || said.equals("null")) {
                        if (turn < 300 && page != null) page.postDelayed(() -> collect(type, turn + 1), 200);
                        else say("The file did not come.");
                        return;
                    }
                    try {
                        JSONObject file = new JSONObject(said);
                        saving = Base64.decode(file.getString("data"), Base64.DEFAULT);
                        String name = file.optString("name").replaceAll("[\\\\/:*?\"<>|\\p{Cntrl}]", "_");
                        String kind = file.optString("type").split(";")[0];
                        if (kind.isEmpty()) kind = type == null || type.isEmpty() ? "application/octet-stream" : type;
                        startActivityForResult(new Intent(Intent.ACTION_CREATE_DOCUMENT)
                                .addCategory(Intent.CATEGORY_OPENABLE).setType(kind)
                                .putExtra(Intent.EXTRA_TITLE, name.isEmpty() ? "opti-oignon" : name), SAVE);
                    } catch (JSONException | IllegalArgumentException | ActivityNotFoundException wrong) {
                        saving = null;
                        say("The file could not be saved.");
                    }
                });
    }

    @Override
    protected void onActivityResult(int code, int result, Intent data) {
        if (code == PICK && picking != null) {
            Uri[] chosen = null;
            if (result == RESULT_OK && data != null) {
                if (data.getClipData() != null) {
                    chosen = new Uri[data.getClipData().getItemCount()];
                    for (int i = 0; i < chosen.length; i++) chosen[i] = data.getClipData().getItemAt(i).getUri();
                } else if (data.getData() != null) {
                    chosen = new Uri[] {data.getData()};
                }
            }
            picking.onReceiveValue(chosen);
            picking = null;
        } else if (code == SAVE) {
            byte[] bytes = saving;
            saving = null;
            if (result != RESULT_OK || data == null || data.getData() == null) return;
            if (bytes == null) {
                say("The file could not be saved: ask for it again.");
                return;
            }
            try (OutputStream out = getContentResolver().openOutputStream(data.getData(), "wt")) {
                if (out == null) throw new IOException();
                out.write(bytes);
                say("Saved.");
            } catch (IOException | SecurityException wrong) {
                say("The file could not be saved.");
            }
        }
    }

    // -- The address ------------------------------------------------------------------------------------------------

    private void ask(String trouble) {
        close();
        frame.removeAllViews();
        int side = dp(24);
        LinearLayout form = new LinearLayout(this);
        form.setOrientation(LinearLayout.VERTICAL);
        form.setGravity(Gravity.CENTER_VERTICAL);
        form.setPadding(side, side, side, side);
        TextView title = text("Opti-Oignon", 34, R.color.ink);
        title.setTypeface(Typeface.create("serif", Typeface.ITALIC));
        form.addView(title);
        if (trouble != null) form.addView(text(trouble, 17, R.color.accent));
        form.addView(text("Your models run on your computer. This phone opens the interface it serves.", 16,
                R.color.quiet));
        TextView label = text("Address of your computer", 14, R.color.ink);
        form.addView(label);
        EditText field = new EditText(this);
        field.setId(View.generateViewId());
        label.setLabelFor(field.getId());
        field.setSingleLine(true);
        field.setInputType(InputType.TYPE_CLASS_TEXT | InputType.TYPE_TEXT_VARIATION_URI);
        field.setImeOptions(EditorInfo.IME_ACTION_GO);
        field.setTextColor(getColor(R.color.ink));
        field.setText(origin != null ? origin : FIRST);
        field.setMinHeight(dp(48));
        form.addView(field);
        TextView wrong = text("", 14, R.color.accent);
        Button go = new Button(this);
        go.setText(trouble == null ? "Open" : "Try again");
        go.setAllCaps(false);
        go.setMinHeight(dp(48));
        go.setOnClickListener(view -> {
            String typed = Address.of(field.getText().toString());
            if (typed == null) {
                wrong.setText("Type a name and a port, such as localhost:8001, or an https address.");
                return;
            }
            origin = typed;
            kept().edit().putString("address", typed).apply();
            open(null);
        });
        field.setOnEditorActionListener((view, action, event) -> go.performClick());
        form.addView(go);
        form.addView(wrong);
        ScrollView scroll = new ScrollView(this);
        scroll.setFillViewport(true);
        scroll.addView(form);
        frame.addView(scroll);
    }

    private TextView text(String words, int size, int colour) {
        TextView view = new TextView(this);
        view.setText(words);
        view.setTextSize(size);
        view.setTextColor(getColor(colour));
        view.setPadding(0, dp(8), 0, dp(8));
        return view;
    }

    private int dp(int size) {
        return Math.round(size * getResources().getDisplayMetrics().density);
    }

    private void say(String words) {
        Toast.makeText(this, words, Toast.LENGTH_LONG).show();
    }

    // -- The phone's own gestures -------------------------------------------------------------------------------------

    @Override
    public void onBackPressed() {
        if (page != null && page.canGoBack()) page.goBack();
        else if (page != null) ask(null);
        else super.onBackPressed();
    }

    @Override
    protected void onSaveInstanceState(Bundle state) {
        super.onSaveInstanceState(state);
        if (page != null) page.saveState(state);
    }

    @Override
    protected void onResume() {
        super.onResume();
        if (page != null) page.onResume();
        paint();
    }

    @Override
    protected void onPause() {
        CookieManager.getInstance().flush();
        if (page != null) page.onPause();
        super.onPause();
    }

    @Override
    protected void onDestroy() {
        close();
        super.onDestroy();
    }
}
