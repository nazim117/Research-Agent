package tools

import (
	"fmt"
	"net"
	"net/http"
	"net/netip"
	"syscall"
	"time"
)

// web_fetch opens URLs that came from search results or from a user's
// question, and this server sits on the same private network as Qdrant,
// SearXNG and the host machine.  Without a check, a URL such as
// http://qdrant:6333/collections or http://169.254.169.254/ (cloud
// credentials) would be fetched and handed to the LLM.  That is server-side
// request forgery (SSRF).
//
// The check runs on the IP address being dialled, not on the URL's text.  A
// text check misses a public hostname whose DNS points at a private address,
// a redirect to one, and a DNS answer that changes between check and use.
// Dialer.Control sees the final address of every connection, so all three
// are covered.

// blockedPrefixes are the non-public ranges that netip's own methods
// (IsGlobalUnicast, IsPrivate) let through.
var blockedPrefixes = []netip.Prefix{
	netip.MustParsePrefix("0.0.0.0/8"),       // "this network"; reaches localhost on Linux
	netip.MustParsePrefix("100.64.0.0/10"),   // carrier-grade NAT, also Tailscale
	netip.MustParsePrefix("192.0.0.0/24"),    // IETF protocol assignments
	netip.MustParsePrefix("192.0.2.0/24"),    // documentation
	netip.MustParsePrefix("198.18.0.0/15"),   // benchmarking
	netip.MustParsePrefix("198.51.100.0/24"), // documentation
	netip.MustParsePrefix("203.0.113.0/24"),  // documentation
	netip.MustParsePrefix("240.0.0.0/4"),     // reserved
	// IPv6 ranges that carry an IPv4 address inside, so could smuggle a
	// private one past the checks above.
	netip.MustParsePrefix("64:ff9b::/96"),   // NAT64
	netip.MustParsePrefix("64:ff9b:1::/48"), // local-use NAT64
	netip.MustParsePrefix("2001::/32"),      // Teredo
	netip.MustParsePrefix("2002::/16"),      // 6to4
	netip.MustParsePrefix("::/96"),          // IPv4-compatible
	netip.MustParsePrefix("fec0::/10"),      // old site-local
}

// isPublicAddr reports whether addr is on the public internet.
func isPublicAddr(addr netip.Addr) bool {
	addr = addr.Unmap() // ::ffff:127.0.0.1 is 127.0.0.1
	if !addr.IsGlobalUnicast() || addr.IsPrivate() {
		return false // loopback, link-local, multicast, RFC 1918, fc00::/7
	}
	for _, p := range blockedPrefixes {
		if p.Contains(addr) {
			return false
		}
	}
	return true
}

// newFetchClient returns an HTTP client that connects only to addresses
// allow accepts.
//
// It ignores HTTP_PROXY on purpose: through a proxy the address dialled is
// the proxy's, and the check would say nothing about the real destination.
func newFetchClient(allow func(netip.Addr) bool) *http.Client {
	dialer := &net.Dialer{
		Timeout: 10 * time.Second,
		Control: func(_, address string, _ syscall.RawConn) error {
			ap, err := netip.ParseAddrPort(address)
			if err != nil {
				return fmt.Errorf("unexpected address %q: %w", address, err)
			}
			if !allow(ap.Addr()) {
				return fmt.Errorf("%s is not a public internet address", ap.Addr())
			}
			return nil
		},
	}
	return &http.Client{
		Timeout: 15 * time.Second,
		Transport: &http.Transport{
			Proxy:               nil,
			DialContext:         dialer.DialContext,
			ForceAttemptHTTP2:   true,
			TLSHandshakeTimeout: 10 * time.Second,
			MaxIdleConns:        20,
			IdleConnTimeout:     30 * time.Second,
		},
	}
}
