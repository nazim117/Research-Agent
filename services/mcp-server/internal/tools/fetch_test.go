package tools

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/netip"
	"strings"
	"testing"
)

type fetched struct {
	URL         string `json:"url"`
	FinalURL    string `json:"final_url"`
	Status      int    `json:"status"`
	ContentType string `json:"content_type"`
	Body        string `json:"body"`
	Truncated   bool   `json:"truncated"`
}

// allowAnyAddress lets web_fetch reach httptest servers, which listen on
// 127.0.0.1, for the length of one test.
func allowAnyAddress(t *testing.T) {
	t.Helper()
	saved := fetchClient
	fetchClient = newFetchClient(func(netip.Addr) bool { return true })
	t.Cleanup(func() { fetchClient = saved })
}

func fetchFrom(t *testing.T, contentType, body string) fetched {
	t.Helper()
	allowAnyAddress(t)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", contentType)
		w.Write([]byte(body))
	}))
	defer srv.Close()
	return mustFetch(t, srv.URL)
}

func mustFetch(t *testing.T, url string) fetched {
	t.Helper()
	res, err := webFetch(map[string]any{"url": url})
	if err != nil || res.IsError {
		t.Fatalf("webFetch(%s) failed: err=%v result=%+v", url, err, res.Content)
	}
	var out fetched
	if err := json.Unmarshal([]byte(res.Content[0].Text), &out); err != nil {
		t.Fatal(err)
	}
	return out
}

func fetchError(t *testing.T, url string) string {
	t.Helper()
	res, err := webFetch(map[string]any{"url": url})
	if err != nil {
		t.Fatal(err)
	}
	if !res.IsError {
		t.Fatalf("webFetch(%s) should have been refused, got %s", url, res.Content[0].Text)
	}
	return res.Content[0].Text
}

func TestIsPublicAddr(t *testing.T) {
	for addr, want := range map[string]bool{
		"8.8.8.8":                true,
		"172.32.0.1":             true, // just outside 172.16.0.0/12
		"2606:4700:4700::1111":   true,
		"127.0.0.1":              false,
		"0.0.0.0":                false,
		"10.0.0.5":               false,
		"172.18.0.2":             false, // Docker bridge
		"192.168.1.1":            false,
		"169.254.169.254":        false, // cloud metadata
		"100.100.1.1":            false,
		"224.0.0.1":              false,
		"255.255.255.255":        false,
		"::1":                    false,
		"::":                     false,
		"fe80::1":                false,
		"fd00::1":                false,
		"::ffff:127.0.0.1":       false,
		"::127.0.0.1":            false,
		"64:ff9b::7f00:1":        false,
		"64:ff9b::a9fe:a9fe":     false,
		"2002:7f00:1::":          false,
		"2001:0:4136:e378::7f00": false,
	} {
		if got := isPublicAddr(netip.MustParseAddr(addr)); got != want {
			t.Errorf("isPublicAddr(%s) = %v, want %v", addr, got, want)
		}
	}
}

func TestWebFetchRefusesLocalServices(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
		t.Error("the local server must not be contacted")
	}))
	defer srv.Close()
	port := srv.URL[strings.LastIndex(srv.URL, ":"):]

	// Different spellings of the same machine, including a DNS name.
	for _, u := range []string{srv.URL, "http://localhost" + port, "http://[::ffff:127.0.0.1]" + port, "http://0.0.0.0" + port} {
		if msg := fetchError(t, u); !strings.Contains(msg, "not a public internet address") {
			t.Errorf("%s: unexpected error %q", u, msg)
		}
	}
}

// A public page can redirect to a private address, so every hop is checked.
func TestWebFetchRefusesRedirectToBlockedAddress(t *testing.T) {
	target := httptest.NewUnstartedServer(http.HandlerFunc(func(http.ResponseWriter, *http.Request) {
		t.Error("the redirect target must not be contacted")
	}))
	target.Start()
	defer target.Close()
	blocked := strings.Replace(target.URL, "127.0.0.1", "127.0.0.2", 1)
	srv := httptest.NewServer(http.RedirectHandler(blocked, http.StatusFound))
	defer srv.Close()

	// 127.0.0.1 plays the public site, 127.0.0.2 the private one.
	saved := fetchClient
	fetchClient = newFetchClient(func(a netip.Addr) bool { return a == netip.MustParseAddr("127.0.0.1") })
	defer func() { fetchClient = saved }()

	if msg := fetchError(t, srv.URL); !strings.Contains(msg, "127.0.0.2 is not a public") {
		t.Errorf("unexpected error %q", msg)
	}
}

func TestWebFetchIgnoresProxySettings(t *testing.T) {
	if fetchClient.Transport.(*http.Transport).Proxy != nil {
		t.Error("a proxy would hide the real destination from the address check")
	}
}

func TestWebFetchRejectsOtherSchemes(t *testing.T) {
	for _, u := range []string{"file:///etc/passwd", "gopher://example.com/", "/just/a/path", "example.com", "http://"} {
		if msg := fetchError(t, u); !strings.Contains(msg, "invalid URL") {
			t.Errorf("%s: unexpected error %q", u, msg)
		}
	}
}

func TestWebFetchReturnsPage(t *testing.T) {
	got := fetchFrom(t, "text/html; charset=utf-8", "<p>Café</p>")
	if got.Body != "<p>Café</p>" || got.ContentType != "text/html" || got.Status != 200 || got.Truncated {
		t.Errorf("got %+v", got)
	}
}

func TestWebFetchDecodesCharsets(t *testing.T) {
	const latin1 = "Caf\xe9"
	if got := fetchFrom(t, "text/html; charset=ISO-8859-1", latin1); got.Body != "Café" {
		t.Errorf("header charset: got %q", got.Body)
	}
	page := `<html><head><meta charset="windows-1252"></head>` + latin1
	if got := fetchFrom(t, "text/html", page); !strings.HasSuffix(got.Body, "Café") {
		t.Errorf("meta charset: got %q", got.Body)
	}
}

func TestWebFetchLeavesOutBinaryBodies(t *testing.T) {
	got := fetchFrom(t, "application/pdf", "%PDF-1.7 \xff\xfe")
	if got.Body != "" || got.ContentType != "application/pdf" {
		t.Errorf("got %+v", got)
	}
}

func TestWebFetchTruncatesLongPages(t *testing.T) {
	saved := maxFetchBytes
	maxFetchBytes = 10
	defer func() { maxFetchBytes = saved }()

	if got := fetchFrom(t, "text/plain", "0123456789"); got.Truncated || len(got.Body) != 10 {
		t.Errorf("exactly the cap is not truncated, got %+v", got)
	}
	if got := fetchFrom(t, "text/plain", "0123456789A"); !got.Truncated || got.Body != "0123456789" {
		t.Errorf("got %+v", got)
	}
}
