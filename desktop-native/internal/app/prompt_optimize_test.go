package app

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/coder/websocket"
	"github.com/egoist/mygo/ui"

	"github.com/yetone/alma/desktop-native/internal/api"
	"github.com/yetone/alma/desktop-native/internal/herdr"
	"github.com/yetone/alma/desktop-native/internal/theme"
)

func TestPromptOptimizeChatFlowAndUndo(t *testing.T) {
	t.Setenv("ALMA_NATIVE_PREFS", filepath.Join(t.TempDir(), "prefs.json"))

	var gotReq api.PromptOptimizeRequest
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/prompt/optimize" || r.Method != http.MethodPost {
			http.NotFound(w, r)
			return
		}
		_ = json.NewDecoder(r.Body).Decode(&gotReq)
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(api.PromptOptimizeResponse{
			Prompt: "Please inspect @[Plan](alma://thread/t9) and list the key edge cases.",
			Model:  "openai:gpt-4o-mini",
		})
	}))
	defer srv.Close()

	a := New()
	a.client = api.NewClient(srv.URL)
	a.current = "th-1"
	a.defaultModel = "openai:gpt-5"
	posts := make(chan func(), 8)
	a.post = func(fn func()) { posts <- fn }

	drain := func() {
		t.Helper()
		select {
		case fn := <-posts:
			fn()
		case <-time.After(2 * time.Second):
			t.Fatal("timed out waiting for async optimize callback")
		}
	}

	// Seed draft with an Alma inline reference chip.
	a.draft["th-1"] = "check @Plan"
	a.cmpRefS().toks["th-1"] = []cmpRefToken{{label: "Plan", uri: "alma://thread/t9", kind: "thread"}}

	p := theme.Light()
	tt := ui.NewTester(func(c *ui.Context) {
		txt := a.draft["th-1"]
		ui.Row(c).Width(400).Height(40).Children(func() {
			a.poAction(c, p, "th-1", "openai:gpt-5", &txt, false)
		})
		a.draft["th-1"] = txt
	}, 420, 80)
	tt.Frame()

	// Click Optimize prompt.
	if err := tt.Click("Optimize prompt"); err != nil {
		t.Fatalf("click optimize: %v", err)
	}
	tt.Frame()
	if !a.poEntry("chat:th-1").loading {
		t.Fatal("expected loading state after click")
	}

	drain()
	tt.Frame()

	if gotReq.Prompt != "check @[Plan](alma://thread/t9)" {
		t.Fatalf("expected materialized prompt sent, got %q", gotReq.Prompt)
	}
	if gotReq.Model != "openai:gpt-5" || gotReq.ThreadID != "th-1" || gotReq.Mode != "chat" {
		t.Fatalf("unexpected request metadata: %+v", gotReq)
	}
	if a.draft["th-1"] != "Please inspect @Plan and list the key edge cases." {
		t.Fatalf("expected unmaterialized optimized draft, got %q", a.draft["th-1"])
	}
	if mat := a.cmpRefMaterialize("th-1", a.draft["th-1"]); !strings.Contains(mat, "@[Plan](alma://thread/t9)") {
		t.Fatalf("reference token lost after optimize: %q", mat)
	}

	// Undo restores the exact original draft & tokens.
	if err := tt.Click("Undo optimization"); err != nil {
		t.Fatalf("click undo: %v", err)
	}
	tt.Frame()
	if a.draft["th-1"] != "check @Plan" {
		t.Fatalf("undo did not restore original draft: %q", a.draft["th-1"])
	}
	if a.poEntry("chat:th-1").undo != nil {
		t.Fatal("undo state should clear after revert")
	}
}

func TestPromptOptimizeCancelAndErrorHandling(t *testing.T) {
	t.Setenv("ALMA_NATIVE_PREFS", filepath.Join(t.TempDir(), "prefs.json"))

	started := make(chan struct{}, 1)
	shutdown := make(chan struct{})
	var canceled atomic.Bool
	var failMode atomic.Bool
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = io.Copy(io.Discard, r.Body)
		if failMode.Load() {
			w.WriteHeader(http.StatusBadRequest)
			_ = json.NewEncoder(w).Encode(map[string]string{"error": "No model configured."})
			return
		}
		select {
		case started <- struct{}{}:
		default:
		}
		select {
		case <-r.Context().Done():
			canceled.Store(true)
		case <-shutdown:
		}
	}))
	defer func() {
		close(shutdown)
		srv.Close()
	}()

	a := New()
	a.client = api.NewClient(srv.URL)
	posts := make(chan func(), 8)
	a.post = func(fn func()) { posts <- fn }
	a.draft["th-2"] = "original draft"

	p := theme.Light()
	tt := ui.NewTester(func(c *ui.Context) {
		txt := a.draft["th-2"]
		ui.Row(c).Width(400).Height(40).Children(func() {
			a.poAction(c, p, "th-2", "", &txt, false)
		})
		a.draft["th-2"] = txt
	}, 420, 80)
	tt.Frame()

	// Start in-flight request.
	if err := tt.Click("Optimize prompt"); err != nil {
		t.Fatalf("first click: %v", err)
	}
	tt.Frame()
	select {
	case <-started:
	case <-time.After(2 * time.Second):
		t.Fatal("server never received optimize request")
	}

	// Second click while running cancels cleanly.
	if err := tt.Click("Optimize prompt"); err != nil {
		t.Fatalf("cancel click: %v", err)
	}
	tt.Frame()
	if a.poEntry("chat:th-2").loading {
		t.Fatal("expected loading=false immediately after cancel click")
	}
	deadline := time.Now().Add(2 * time.Second)
	for !canceled.Load() && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if !canceled.Load() {
		t.Fatal("HTTP request context was not cancelled on second click")
	}
	if a.draft["th-2"] != "original draft" {
		t.Fatalf("draft corrupted on cancel: %q", a.draft["th-2"])
	}

	// Drain any stale callback if posted.
	for len(posts) > 0 {
		(<-posts)()
	}

	// Error response shows error toast and keeps draft intact.
	failMode.Store(true)
	tt.Frame()
	if err := tt.Click("Optimize prompt"); err != nil {
		t.Fatalf("error click: %v", err)
	}
	tt.Frame()
	select {
	case fn := <-posts:
		fn()
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for error callback")
	}
	if a.draft["th-2"] != "original draft" {
		t.Fatalf("draft modified on error: %q", a.draft["th-2"])
	}
	if len(a.toasts) == 0 || !strings.Contains(a.toasts[0].title, "No model configured.") {
		t.Fatalf("expected error toast, got %+v", a.toasts)
	}
}

func TestPromptOptimizeHerdrComposerFlow(t *testing.T) {
	t.Setenv("ALMA_NATIVE_PREFS", filepath.Join(t.TempDir(), "prefs.json"))

	var gotMode string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req api.PromptOptimizeRequest
		_ = json.NewDecoder(r.Body).Decode(&req)
		gotMode = req.Mode
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(api.PromptOptimizeResponse{
			Prompt: "Fix the failing unit test in server-go/internal/promptopt and verify with go test.",
		})
	}))
	defer srv.Close()

	a := New()
	a.client = api.NewClient(srv.URL)
	posts := make(chan func(), 8)
	a.post = func(fn func()) { posts <- fn }

	p := theme.Light()
	s := &hdcState{panes: map[string]*hdcPaneSt{}, drafts: map[string]*hdcDraft{}}
	ps := &hdcPaneSt{key: "h:p1", sel: &hdcSel{Pane: herdr.ChatPane{ID: "p1"}}}
	d := s.draft(ps.key)
	d.text = "fix test in promptopt"

	tt := ui.NewTester(func(c *ui.Context) {
		a.hdcComposer(c, p, s, ps, herdr.ChatState{})
	}, 600, 300)
	tt.Frame()

	if err := tt.Click("Optimize prompt"); err != nil {
		t.Fatalf("click herdr optimize: %v", err)
	}
	tt.Frame()

	select {
	case fn := <-posts:
		fn()
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for herdr optimize callback")
	}
	tt.Frame()

	if gotMode != "herdr" {
		t.Fatalf("expected mode=herdr, got %q", gotMode)
	}
	if !strings.Contains(d.text, "server-go/internal/promptopt") {
		t.Fatalf("herdr draft not updated: %q", d.text)
	}

	if err := tt.Click("Undo optimization"); err != nil {
		t.Fatalf("click herdr undo: %v", err)
	}
	tt.Frame()
	if d.text != "fix test in promptopt" {
		t.Fatalf("herdr undo did not restore draft: %q", d.text)
	}
}

func TestPromptOptimizeWhileStreamingAndUndo(t *testing.T) {
	t.Setenv("ALMA_NATIVE_PREFS", filepath.Join(t.TempDir(), "prefs.json"))

	reqs := make(chan api.PromptOptimizeRequest, 4)
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/prompt/optimize" || r.Method != http.MethodPost {
			http.NotFound(w, r)
			return
		}
		calls.Add(1)
		var req api.PromptOptimizeRequest
		_ = json.NewDecoder(r.Body).Decode(&req)
		reqs <- req
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(api.PromptOptimizeResponse{
			Prompt: "Optimized follow-up: " + req.Prompt,
			Model:  "openai:gpt-4o-mini",
		})
	}))
	defer srv.Close()

	a := New()
	t.Cleanup(a.Close)
	a.client = api.NewClient(srv.URL)
	a.current = "th-stream"
	a.defaultModel = "openai:gpt-5"
	a.cmpInit()
	a.cmp.modelsSig = a.cmpModelsSig()
	a.cmp.listsAt = time.Now()
	a.generating["th-stream"] = true
	a.draft["th-stream"] = "check edge cases too"

	posts := make(chan func(), 64)
	a.post = func(fn func()) { posts <- fn }
	drainUntil := func(cond func() bool) {
		t.Helper()
		deadline := time.After(2 * time.Second)
		for !cond() {
			select {
			case fn := <-posts:
				fn()
			case <-deadline:
				t.Fatal("timed out waiting for async callback")
			}
		}
	}

	p := theme.Light()
	tt := ui.NewTester(func(c *ui.Context) {
		ui.Column(c).Width(700).Height(240).Children(func() {
			a.composer(c, p, false)
		})
	}, 720, 260)
	tt.Frame()

	// Optimize prompt is enabled and works while the session is streaming.
	if err := tt.Click("Optimize prompt"); err != nil {
		t.Fatalf("click optimize while streaming: %v", err)
	}
	tt.Frame()
	if !a.poEntry("chat:th-stream").loading {
		t.Fatal("expected loading state after click while streaming")
	}

	drainUntil(func() bool { return !a.poEntry("chat:th-stream").loading })
	tt.Frame()

	if calls.Load() != 1 {
		t.Fatalf("expected 1 optimize request, got %d", calls.Load())
	}
	gotReq := <-reqs
	if gotReq.ThreadID != "th-stream" || gotReq.Mode != "chat" || gotReq.Prompt != "check edge cases too" {
		t.Fatalf("unexpected request: %+v", gotReq)
	}
	if a.draft["th-stream"] != "Optimized follow-up: check edge cases too" {
		t.Fatalf("draft not updated while streaming: %q", a.draft["th-stream"])
	}

	// Undo appears and restores original draft while still streaming.
	if err := tt.Click("Undo optimization"); err != nil {
		t.Fatalf("click undo while streaming: %v", err)
	}
	tt.Frame()
	if a.draft["th-stream"] != "check edge cases too" {
		t.Fatalf("undo while streaming did not restore draft: %q", a.draft["th-stream"])
	}
	if a.poEntry("chat:th-stream").undo != nil {
		t.Fatal("undo state should clear after revert")
	}

	// Transitioning generating true -> false mid-flight still applies cleanly.
	if err := tt.Click("Optimize prompt"); err != nil {
		t.Fatalf("second optimize click: %v", err)
	}
	tt.Frame()
	delete(a.generating, "th-stream")
	drainUntil(func() bool { return !a.poEntry("chat:th-stream").loading })
	tt.Frame()
	if a.draft["th-stream"] != "Optimized follow-up: check edge cases too" {
		t.Fatalf("draft not updated across generating->false transition: %q", a.draft["th-stream"])
	}
}

func TestPromptOptimizeSubmitFollowUpCancelsInFlight(t *testing.T) {
	t.Setenv("ALMA_NATIVE_PREFS", filepath.Join(t.TempDir(), "prefs.json"))

	for _, tc := range []struct {
		name     string
		behavior string
		btnLabel string
		wantQ    int
	}{
		{name: "queue", behavior: "queue", btnLabel: "Queue message", wantQ: 1},
		{name: "steer", behavior: "steer", btnLabel: "Steer", wantQ: 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			started := make(chan struct{}, 1)
			release := make(chan struct{})
			wsConnected := make(chan struct{}, 1)
			wsSent := make(chan string, 4)
			var canceled atomic.Bool
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if r.URL.Path == "/ws" {
					c, err := websocket.Accept(w, r, nil)
					if err != nil {
						return
					}
					defer c.CloseNow()
					select {
					case wsConnected <- struct{}{}:
					default:
					}
					for {
						_, b, err := c.Read(r.Context())
						if err != nil {
							return
						}
						wsSent <- string(b)
					}
				}
				if r.URL.Path != "/api/prompt/optimize" || r.Method != http.MethodPost {
					http.NotFound(w, r)
					return
				}
				_, _ = io.Copy(io.Discard, r.Body)
				select {
				case started <- struct{}{}:
				default:
				}
				select {
				case <-r.Context().Done():
					canceled.Store(true)
				case <-release:
					w.Header().Set("Content-Type", "application/json")
					_ = json.NewEncoder(w).Encode(api.PromptOptimizeResponse{
						Prompt: "STALE OPTIMIZED TEXT",
					})
				}
			}))
			t.Cleanup(func() {
				close(release)
				srv.Close()
			})

			a := New()
			a.client = api.NewClient(srv.URL)
			sock := &api.Socket{URL: "ws" + strings.TrimPrefix(srv.URL, "http") + "/ws"}
			a.socket = sock
			sockCtx, sockCancel := context.WithCancel(context.Background())
			sockDone := make(chan struct{})
			go func() { defer close(sockDone); sock.Run(sockCtx) }()
			t.Cleanup(func() { sockCancel(); <-sockDone; a.Close() })
			select {
			case <-wsConnected:
			case <-time.After(2 * time.Second):
				t.Fatal("test websocket never connected")
			}

			a.current = "th-follow"
			a.defaultModel = "openai:gpt-5"
			a.settingsTree = map[string]any{"chat": map[string]any{"followUpBehavior": tc.behavior}}
			a.cmpInit()
			a.cmp.modelsSig = a.cmpModelsSig()
			a.cmp.listsAt = time.Now()
			a.generating["th-follow"] = true
			a.draft["th-follow"] = "draft follow up"

			posts := make(chan func(), 64)
			a.post = func(fn func()) {
				select {
				case posts <- fn:
				default:
				}
			}

			p := theme.Light()
			tt := ui.NewTester(func(c *ui.Context) {
				ui.Column(c).Width(700).Height(240).Children(func() {
					a.composer(c, p, false)
				})
			}, 720, 260)
			tt.Frame()

			if err := tt.Click("Optimize prompt"); err != nil {
				t.Fatalf("click optimize: %v", err)
			}
			tt.Frame()
			select {
			case <-started:
			case <-time.After(2 * time.Second):
				t.Fatal("server never received optimize request")
			}

			// Submitting the follow-up while optimize is in-flight cancels it.
			if err := tt.Click(tc.btnLabel); err != nil {
				t.Fatalf("click %s: %v", tc.btnLabel, err)
			}
			tt.Frame()

			if a.poEntry("chat:th-follow").loading {
				t.Fatal("expected optimize loading=false immediately after follow-up submit")
			}
			if a.draft["th-follow"] != "" {
				t.Fatalf("expected cleared draft after submit, got %q", a.draft["th-follow"])
			}
			if len(a.cmp.queue["th-follow"]) != tc.wantQ {
				t.Fatalf("queue len=%d, want %d", len(a.cmp.queue["th-follow"]), tc.wantQ)
			}
			if tc.behavior == "steer" {
				select {
				case msg := <-wsSent:
					if !strings.Contains(msg, `"steer_generation"`) || !strings.Contains(msg, "draft follow up") {
						t.Fatalf("unexpected steer payload: %s", msg)
					}
				case <-time.After(2 * time.Second):
					t.Fatal("timed out waiting for steer_generation over websocket")
				}
			}
			deadline := time.Now().Add(2 * time.Second)
			for !canceled.Load() && time.Now().Before(deadline) {
				time.Sleep(10 * time.Millisecond)
			}
			if !canceled.Load() {
				t.Fatal("in-flight optimize HTTP request was not canceled on follow-up submit")
			}

			// Drain any queued callbacks; cleared draft must not be overwritten.
			for len(posts) > 0 {
				(<-posts)()
			}
			if a.draft["th-follow"] != "" {
				t.Fatalf("stale optimize callback overwrote cleared draft: %q", a.draft["th-follow"])
			}
		})
	}
}

func TestPromptOptimizeDisabledWhileSubmitting(t *testing.T) {
	t.Setenv("ALMA_NATIVE_PREFS", filepath.Join(t.TempDir(), "prefs.json"))

	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/api/prompt/optimize" {
			calls.Add(1)
		}
		http.NotFound(w, r)
	}))
	defer srv.Close()

	a := New()
	t.Cleanup(a.Close)
	a.client = api.NewClient(srv.URL)
	posts := make(chan func(), 64)
	a.post = func(fn func()) {
		select {
		case posts <- fn:
		default:
		}
	}
	a.current = ""
	a.defaultModel = "openai:gpt-5"
	a.cmpInit()
	a.cmp.modelsSig = a.cmpModelsSig()
	a.cmp.listsAt = time.Now()
	a.cmp.submitting = true
	a.draft[""] = "optimized draft"
	a.poEntry("chat:").undo = &promptOptUndo{
		original:  "raw draft",
		optimized: "optimized draft",
	}

	p := theme.Light()
	tt := ui.NewTester(func(c *ui.Context) {
		ui.Column(c).Width(700).Height(240).Children(func() {
			a.composer(c, p, false)
		})
	}, 720, 260)
	tt.Frame()

	// Undo button must be hidden while submitting.
	if err := tt.Click("Undo optimization"); err == nil {
		t.Fatal("expected Undo optimization button to be hidden while submitting")
	}
	// Clicking Optimize prompt must be a no-op while submitting (button remains rendered & disabled).
	if err := tt.Click("Optimize prompt"); err != nil {
		t.Fatalf("expected Optimize prompt button to remain rendered while submitting: %v", err)
	}
	tt.Frame()
	if a.poEntry("chat:").loading || calls.Load() != 0 {
		t.Fatalf("optimize started while submitting: loading=%v calls=%d", a.poEntry("chat:").loading, calls.Load())
	}

	// Blank side chat creation (ux34Busy[draftKey]) also disables optimize & undo.
	draftKey := ux34DraftKey("parent-1")
	ux34Busy[draftKey] = true
	t.Cleanup(func() { delete(ux34Busy, draftKey) })
	a.cmp.submitting = false
	a.current = draftKey
	a.draft[draftKey] = "optimized side draft"
	a.poEntry("chat:" + draftKey).undo = &promptOptUndo{
		original:  "raw side draft",
		optimized: "optimized side draft",
	}
	tt.Frame()

	if err := tt.Click("Undo optimization"); err == nil {
		t.Fatal("expected Undo optimization button to be hidden while side chat is creating")
	}
	if err := tt.Click("Optimize prompt"); err != nil {
		t.Fatalf("expected Optimize prompt button to remain rendered while side chat is creating: %v", err)
	}
	tt.Frame()
	if a.poEntry("chat:"+draftKey).loading || calls.Load() != 0 {
		t.Fatalf("optimize started while side chat creating: loading=%v calls=%d", a.poEntry("chat:"+draftKey).loading, calls.Load())
	}
}
