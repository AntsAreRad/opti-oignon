package org.optioignon.phone;

import java.net.URI;
import java.util.Locale;

/** The address of the computer that runs Opti-Oignon, as typed, and the pages that belong to it. No Android class here:
 *  the rules are checked on any JVM. */
final class Address {
    private Address() {}

    /** The origin of what was typed ("https://name:port"), or null when it is no address this app opens: https for any
     *  name, http for this phone's own loopback alone, never a user name, a path, a query or a fragment. */
    static String of(String typed) {
        if (typed == null) return null;
        String text = typed.trim();
        if (text.isEmpty() || text.length() > 300) return null;
        if (!text.contains("://")) text = (loopback(text.split("[:/]", 2)[0]) ? "http://" : "https://") + text;
        URI uri;
        try {
            uri = new URI(text);
        } catch (java.net.URISyntaxException wrong) {
            return null;
        }
        String path = uri.getRawPath();
        if (uri.getRawUserInfo() != null || uri.getRawQuery() != null || uri.getRawFragment() != null) return null;
        if (path != null && !path.isEmpty() && !path.equals("/")) return null;
        return origin(uri);
    }

    /** Whether a page or a request at this url is the computer's own. */
    static boolean owns(String origin, String url) {
        if (origin == null || url == null) return false;
        try {
            return origin.equals(origin(new URI(url)));
        } catch (java.net.URISyntaxException wrong) {
            // A url Java cannot read whole is compared by what comes before its path
            return url.startsWith(origin + "/") && !url.substring(origin.length()).contains("\\");
        }
    }

    private static String origin(URI uri) {
        String scheme = uri.getScheme();
        String host = uri.getHost();
        if (scheme == null || host == null) return null;
        scheme = scheme.toLowerCase(Locale.ROOT);
        host = host.toLowerCase(Locale.ROOT);
        if (!scheme.equals("https") && !(scheme.equals("http") && loopback(host))) return null;
        int port = uri.getPort();
        if (port == 0 || port > 65535) return null;
        boolean usual = port == -1 || port == (scheme.equals("https") ? 443 : 80);
        return scheme + "://" + host + (usual ? "" : ":" + port);
    }

    private static boolean loopback(String host) {
        String name = host.toLowerCase(Locale.ROOT);
        return name.equals("localhost") || name.equals("127.0.0.1");
    }
}
