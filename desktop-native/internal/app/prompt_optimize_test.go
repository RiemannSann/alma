package app

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"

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

func TestPromptOptimizeContextAttachmentsWorkspaceAndHerdrMeta(t *testing.T) {
	t.Setenv("ALMA_NATIVE_PREFS", filepath.Join(t.TempDir(), "prefs.json"))

	var chatReq api.PromptOptimizeRequest
	var herdrReq api.PromptOptimizeRequest
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req api.PromptOptimizeRequest
		_ = json.NewDecoder(r.Body).Decode(&req)
		if req.Mode == "herdr" {
			herdrReq = req
		} else {
			chatReq = req
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(api.PromptOptimizeResponse{Prompt: "Optimized: " + req.Prompt})
	}))
	defer srv.Close()

	a := New()
	a.client = api.NewClient(srv.URL)
	a.current = "th-ctx"
	wsID := "ws-1"
	a.threads = []api.Thread{{ID: "th-ctx", WorkspaceID: &wsID}}
	a.cmp.ws = &cmpWsState{
		list: []api.CmpWorkspace{{ID: "ws-1", Name: "alma", Path: "/Users/dev/secret-parent/alma"}},
	}
	a.cmp.atts = map[string][]*cmpAtt{
		"th-ctx": {
			{name: "shot.png", mediaType: "image/png", dataURL: "data:image/png;base64,SUPER_SECRET_BYTES"},
			{name: "", filePath: "/Users/dev/private/auth.go", mediaType: "text/plain"},
			{name: "broken.pdf", mediaType: "application/pdf", failed: true},
		},
	}
	posts := make(chan func(), 8)
	a.post = func(fn func()) { posts <- fn }
	a.draft["th-ctx"] = "check this"
	a.poStartChat("th-ctx", "openai:gpt-5", "check this")
	select {
	case fn := <-posts:
		fn()
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for chat optimize callback")
	}

	if chatReq.Workspace != "alma" {
		t.Fatalf("expected chat workspace=alma, got %q", chatReq.Workspace)
	}
	if len(chatReq.Attachments) != 2 || chatReq.Attachments[0] != "image: shot.png" || chatReq.Attachments[1] != "file: auth.go" {
		t.Fatalf("unexpected chat attachment labels: %+v", chatReq.Attachments)
	}
	for _, lbl := range chatReq.Attachments {
		if strings.Contains(lbl, "SUPER_SECRET_BYTES") || strings.Contains(lbl, "/Users/dev") {
			t.Fatalf("attachment label leaked raw data or full path: %q", lbl)
		}
	}

	// Herdr composer metadata + attachments (including cwd basename fallback).
	ps := &hdcPaneSt{
		key: "h:p2",
		sel: &hdcSel{
			Pane: herdr.ChatPane{
				ID:    "p2",
				Cwd:   "/Users/dev/repos/alma-native",
				Agent: "claude",
			},
		},
	}
	d := &hdcDraft{
		text: "fix race",
		atts: []*hdcAtt{
			{id: "a1", name: "trace.log", path: "/tmp/trace.log"},
		},
	}
	a.poStartHerdr(ps, d)
	select {
	case fn := <-posts:
		fn()
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for herdr optimize callback")
	}
	if herdrReq.Mode != "herdr" || herdrReq.Workspace != "alma-native" || herdrReq.Agent != "Claude" {
		t.Fatalf("unexpected herdr metadata: %+v", herdrReq)
	}
	if len(herdrReq.Attachments) != 1 || herdrReq.Attachments[0] != "file: trace.log" {
		t.Fatalf("unexpected herdr attachments: %+v", herdrReq.Attachments)
	}
}

func TestPromptOptimizeSkillChipPreservationAndUndo(t *testing.T) {
	t.Setenv("ALMA_NATIVE_PREFS", filepath.Join(t.TempDir(), "prefs.json"))

	enabled := map[string]bool{"pdf": true, "code-review": true}
	raw := "<pdf> review <code-review> and ignore <not-a-skill> <appshot><pdf></appshot>"
	skills := poExtractSkillTokens(raw, enabled)
	if len(skills) != 2 || skills[0] != "pdf" || skills[1] != "code-review" {
		t.Fatalf("unexpected extracted skills: %+v", skills)
	}
	// Escaped skill is unescaped in place; dropped skill is restored at front.
	restored := poRestoreSkillTokens(`Please inspect \<code-review\> thoroughly.`, skills)
	if restored != "<pdf> Please inspect <code-review> thoroughly." {
		t.Fatalf("unexpected restored skill text: %q", restored)
	}
	// Backtick-wrapped skill is unwrapped in place when bare chip is missing.
	restoredTick := poRestoreSkillTokens("Use `<pdf>` and <code-review> now.", skills)
	if restoredTick != "Use <pdf> and <code-review> now." {
		t.Fatalf("unexpected backtick-restored skill text: %q", restoredTick)
	}
	// Literal inline code `<pdf>` without a bare chip must NOT be extracted or mutated.
	if got := poExtractSkillTokens("Explain `<pdf>` and \\<code-review\\>", enabled); len(got) != 0 {
		t.Fatalf("literal code/escaped skills should not be extracted: %+v", got)
	}
	// When a bare <pdf> chip is already present, a separate literal `<pdf>` code span stays intact.
	if got := poRestoreSkillTokens("<pdf> Explain `<pdf>` syntax.", []string{"pdf"}); got != "<pdf> Explain `<pdf>` syntax." {
		t.Fatalf("literal backtick skill mutated when bare chip present: %q", got)
	}

	// End-to-end chat flow: server drops <pdf> and escapes <code-review>, client preserves both and Undo reverts.
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(api.PromptOptimizeResponse{
			Prompt: `Summarize @[Spec](alma://file/spec.md) using \<code-review\>.`,
		})
	}))
	defer srv.Close()

	a := New()
	a.client = api.NewClient(srv.URL)
	a.cmp.skillList = []api.SKSkill{
		{ID: "s1", Name: "pdf", Enabled: true},
		{ID: "s2", Name: "code-review", Enabled: true},
		{ID: "s3", Name: "disabled-skill", Enabled: false},
	}
	posts := make(chan func(), 8)
	a.post = func(fn func()) { posts <- fn }

	origDraft := "<pdf> check @Spec with <code-review>"
	a.draft["th-sk"] = origDraft
	a.cmpRefS().toks["th-sk"] = []cmpRefToken{{label: "Spec", uri: "alma://file/spec.md", kind: "file"}}

	a.poStartChat("th-sk", "openai:gpt-5", origDraft)
	select {
	case fn := <-posts:
		fn()
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for skill optimize callback")
	}

	want := "<pdf> Summarize @Spec using <code-review>."
	if a.draft["th-sk"] != want {
		t.Fatalf("expected %q, got %q", want, a.draft["th-sk"])
	}
	// Undo pops back to original draft with both <skill> chips and @Spec token intact.
	u, ok := poPopUndo(a.poEntry("chat:th-sk"))
	if !ok || u.original != origDraft || len(u.tokens) != 1 || u.tokens[0].uri != "alma://file/spec.md" {
		t.Fatalf("unexpected undo entry: ok=%v u=%+v", ok, u)
	}
}

func TestPromptOptimizeSSEStreamingUXAndManualEditGuard(t *testing.T) {
	t.Setenv("ALMA_NATIVE_PREFS", filepath.Join(t.TempDir(), "prefs.json"))

	// Verify poStreamSnippet strips leading fence/tag and truncates cleanly.
	if got := poStreamSnippet("```markdown\nHello world"); got != "Hello world" {
		t.Fatalf("poStreamSnippet fence strip = %q", got)
	}
	if got := poStreamSnippet("<draft_prompt>\nTight rewrite"); got != "Tight rewrite" {
		t.Fatalf("poStreamSnippet tag strip = %q", got)
	}
	long := strings.Repeat("word ", 20)
	if got := poStreamSnippet(long); !strings.HasPrefix(got, "…") || len([]rune(got)) > poStreamSnippetMax {
		t.Fatalf("poStreamSnippet truncation invalid: %q (len=%d)", got, len([]rune(got)))
	}

	releaseDone := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream; charset=utf-8")
		fl, _ := w.(http.Flusher)
		_, _ = io.WriteString(w, "data: {\"delta\":\"Streaming draft preview\"}\n\n")
		if fl != nil {
			fl.Flush()
		}
		<-releaseDone
		_, _ = io.WriteString(w, "data: {\"done\":true,\"prompt\":\"Final cleaned prompt.\",\"model\":\"openai:gpt-4o-mini\"}\n\n")
		if fl != nil {
			fl.Flush()
		}
	}))
	defer srv.Close()

	a := New()
	a.client = api.NewClient(srv.URL)
	posts := make(chan func(), 16)
	a.post = func(fn func()) { posts <- fn }
	a.draft["th-sse"] = "rough draft"

	a.poStartChat("th-sse", "openai:gpt-5", "rough draft")

	// Wait for first delta callback.
	select {
	case fn := <-posts:
		fn()
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for SSE delta update")
	}
	e := a.poEntry("chat:th-sse")
	if !e.loading || e.streamed != "Streaming draft preview" {
		t.Fatalf("expected live streaming preview, got loading=%v streamed=%q", e.loading, e.streamed)
	}
	// Original draft stays untouched while streaming (no flicker / safe cancel).
	if a.draft["th-sse"] != "rough draft" {
		t.Fatalf("draft modified mid-stream: %q", a.draft["th-sse"])
	}

	// Render frame with streaming preview pill visible.
	p := theme.Light()
	tt := ui.NewTester(func(c *ui.Context) {
		txt := a.draft["th-sse"]
		ui.Row(c).Width(420).Height(40).Children(func() {
			a.poAction(c, p, "th-sse", "openai:gpt-5", &txt, false)
		})
	}, 440, 80)
	tt.Frame()
	if !tt.HasText("Streaming draft preview") {
		t.Fatalf("expected streaming preview pill text in frame, got %q", tt.Texts())
	}

	close(releaseDone)
	deadline := time.After(2 * time.Second)
	for e.loading {
		select {
		case fn := <-posts:
			fn()
		case <-deadline:
			t.Fatal("timed out waiting for SSE completion")
		}
	}
	if a.draft["th-sse"] != "Final cleaned prompt." || e.streamed != "" {
		t.Fatalf("unexpected post-SSE state: draft=%q streamed=%q", a.draft["th-sse"], e.streamed)
	}

	// Mid-flight manual edit guard: if user edits while streaming, completion must NOT clobber.
	releaseDone = make(chan struct{})
	close(releaseDone)
	a.draft["th-sse"] = "v1"
	a.poStartChat("th-sse", "openai:gpt-5", "v1")
	a.draft["th-sse"] = "user manually edited"
	deadline = time.After(2 * time.Second)
	for e.loading {
		select {
		case fn := <-posts:
			fn()
		case <-deadline:
			t.Fatal("timed out waiting for edited SSE completion")
		}
	}
	if a.draft["th-sse"] != "user manually edited" {
		t.Fatalf("mid-flight edit was clobbered: %q", a.draft["th-sse"])
	}
}

func TestPromptOptimizeMultiLevelUndoStack(t *testing.T) {
	t.Setenv("ALMA_NATIVE_PREFS", filepath.Join(t.TempDir(), "prefs.json"))

	e := &promptOptEntry{}
	initToks := []cmpRefToken{{label: "Init", uri: "alma://thread/t0", kind: "thread"}}

	// Push 13 consecutive optimizations (> poMaxUndo=10).
	cur := "draft-0"
	for i := 1; i <= 13; i++ {
		next := "draft-" + string(rune('a'+i-1))
		var toks []cmpRefToken
		if i == 1 {
			toks = initToks
		}
		poPushUndo(e, promptOptUndo{original: cur, optimized: next, tokens: toks})
		cur = next
	}
	if len(e.undo) != poMaxUndo {
		t.Fatalf("expected bounded undo len=%d, got %d", poMaxUndo, len(e.undo))
	}
	// Bottom of stack must preserve the true initial draft & original tokens.
	if e.undo[0].original != "draft-0" || len(e.undo[0].tokens) != 1 || e.undo[0].tokens[0].uri != "alma://thread/t0" {
		t.Fatalf("true initial draft lost after bounding: %+v", e.undo[0])
	}

	// Popping all the way down reaches draft-0 and leaves e.undo == nil.
	var last promptOptUndo
	steps := 0
	for {
		u, ok := poPopUndo(e)
		if !ok {
			break
		}
		last = u
		steps++
	}
	if steps != poMaxUndo || last.original != "draft-0" || e.undo != nil {
		t.Fatalf("unexpected pop sequence: steps=%d last=%+v undo=%v", steps, last, e.undo)
	}

	// Manual edit away clears the undo stack.
	poPushUndo(e, promptOptUndo{original: "raw", optimized: "opt-1"})
	poPushUndo(e, promptOptUndo{original: "opt-1", optimized: "opt-2"})
	poSyncUndo(e, "opt-2")
	if len(e.undo) != 2 {
		t.Fatalf("expected undo stack intact when draft unchanged, got %d", len(e.undo))
	}
	poSyncUndo(e, "opt-2 edited")
	if e.undo != nil {
		t.Fatalf("expected undo cleared on manual edit, got %+v", e.undo)
	}
}

func TestPromptOptimizePerSlotTooltipsAndBoundedEviction(t *testing.T) {
	t.Setenv("ALMA_NATIVE_PREFS", filepath.Join(t.TempDir(), "prefs.json"))

	a := New()
	e1 := a.poEntry("chat:slot-1")
	e2 := a.poEntry("chat:slot-2")
	e1.tipShut = true
	e1.undoTipShut = true
	if e2.tipShut || e2.undoTipShut {
		t.Fatal("tooltip shut state leaked across distinct slots")
	}

	// Mark slot-1 as loading and slot-2 as having undo history; create > poMaxEntries idle slots.
	e1.loading = true
	poPushUndo(e2, promptOptUndo{original: "a", optimized: "b"})

	for i := 0; i < poMaxEntries+20; i++ {
		_ = a.poEntry("chat:idle-" + string(rune('A'+i/26)) + string(rune('a'+i%26)))
	}
	if len(a.po.entries) > poMaxEntries {
		t.Fatalf("expected entries bounded to <= %d, got %d", poMaxEntries, len(a.po.entries))
	}
	if _, ok := a.po.entries["chat:slot-1"]; !ok {
		t.Fatal("active loading slot was evicted")
	}
	if _, ok := a.po.entries["chat:slot-2"]; !ok {
		t.Fatal("slot with active undo stack was evicted")
	}

	// Once slot-2 clears undo via poCancel(..., true), further pressure can evict it.
	a.poCancel("chat:slot-2", true)
	if a.po.entries["chat:slot-2"].undo != nil {
		t.Fatal("poCancel(clearUndo=true) did not clear undo")
	}

	// Oversized protected map evicts back to poMaxEntries as soon as entries turn idle,
	// and deleting a draft removes its slot immediately.
	a2 := New()
	for i := 0; i < poMaxEntries+5; i++ {
		slot := "chat:prot-" + string(rune('A'+i/26)) + string(rune('a'+i%26))
		poPushUndo(a2.poEntry(slot), promptOptUndo{original: "x", optimized: "y"})
	}
	if len(a2.po.entries) != poMaxEntries+5 {
		t.Fatalf("expected all protected entries kept, got %d", len(a2.po.entries))
	}
	// Deleting a draft via uxDraftForget removes its slot and triggers eviction check.
	a2.uxDraftForget("prot-Aa")
	if _, ok := a2.po.entries["chat:prot-Aa"]; ok {
		t.Fatal("uxDraftForget left deleted thread's prompt optimizer slot behind")
	}
	// Clearing undo via poAction manual edit evicts idle slots back down to poMaxEntries.
	for i := 1; i < 6; i++ {
		key := "prot-" + string(rune('A'+i/26)) + string(rune('a'+i%26))
		a2.po.entries["chat:"+key].undo = nil
	}
	a2.poMaybeEvict("")
	if len(a2.po.entries) > poMaxEntries {
		t.Fatalf("expected eviction back to <= %d after entries turned idle, got %d", poMaxEntries, len(a2.po.entries))
	}

	// Cancelling a loading-only entry (clearUndo=false) on an oversized map also triggers eviction.
	a3 := New()
	for i := 0; i < poMaxEntries+2; i++ {
		slot := "chat:load-" + string(rune('A'+i/26)) + string(rune('a'+i%26))
		a3.poEntry(slot).loading = true
	}
	a3.poCancel("chat:load-Aa", false)
	a3.poCancel("chat:load-Ab", false)
	if len(a3.po.entries) > poMaxEntries {
		t.Fatalf("expected poCancel(clearUndo=false) to evict newly idle entries down to <= %d, got %d", poMaxEntries, len(a3.po.entries))
	}
}

func TestPromptOptimizeKeyboardShortcutAndZeroConflicts(t *testing.T) {
	t.Setenv("ALMA_NATIVE_PREFS", filepath.Join(t.TempDir(), "prefs.json"))

	// 1. Default binding exists in kbSConfigs and has zero default conflicts.
	cfg := kbConfig(t, "optimizePrompt")
	if cfg.mac != "Cmd+Alt+P" || cfg.other != "Ctrl+Alt+P" {
		t.Fatalf("unexpected default optimizePrompt shortcut: mac=%q other=%q", cfg.mac, cfg.other)
	}
	if !kbSExplain["optimizePrompt"] {
		t.Fatal("optimizePrompt missing from kbSExplain")
	}
	a := New()
	if conflicts := kbSConflicts(&a.sw); len(conflicts) != 0 {
		t.Fatalf("default keybinding conflicts detected: %v", conflicts)
	}

	// Tooltip includes formatted shortcut label.
	if tip := a.poTipWithShortcut("Optimize prompt"); !strings.Contains(tip, "Optimize prompt (") {
		t.Fatalf("expected shortcut label in tooltip, got %q", tip)
	}

	// 2. Focused chat composer shortcut triggers optimize, second press cancels.
	started := make(chan struct{}, 2)
	release := make(chan struct{})
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		select {
		case started <- struct{}{}:
		default:
		}
		select {
		case <-r.Context().Done():
		case <-release:
		}
	}))
	defer func() {
		close(release)
		srv.Close()
	}()

	a.client = api.NewClient(srv.URL)
	a.current = "th-k"
	a.defaultModel = "openai:gpt-5"
	a.cmpInit()
	a.cmp.modelsSig = a.cmpModelsSig()
	a.cmp.listsAt = time.Now()
	a.draft["th-k"] = "improve this prompt"
	posts := make(chan func(), 16)
	a.post = func(fn func()) { posts <- fn }

	binding, ok := a.palBinding("optimizePrompt")
	if !ok {
		t.Fatal("optimizePrompt binding not found")
	}
	mods, keyCode, ok := kbSParse(binding)
	if !ok {
		t.Fatalf("failed to parse binding %q", binding)
	}

	p := theme.Light()
	tt := ui.NewTester(func(c *ui.Context) {
		ui.Column(c).Width(700).Height(240).Children(func() {
			a.composer(c, p, false)
		})
	}, 720, 260)
	tt.Frame()

	// Unrelated key (Cmd+P) does not trigger optimizePrompt.
	tt.Key(ui.Cmd, ui.KeyP)
	tt.Frame()
	if a.poEntry("chat:th-k").loading {
		t.Fatal("unrelated Cmd+P should not trigger optimizePrompt")
	}

	// Open command palette suppresses shortcut.
	a.pal.open = true
	tt.Key(mods, keyCode)
	tt.Frame()
	if a.poEntry("chat:th-k").loading {
		t.Fatal("optimizePrompt should not fire while command palette is open")
	}
	a.pal.open = false

	// Shortcut on focused chat composer starts optimization.
	tt.Key(mods, keyCode)
	tt.Frame()
	if !a.poEntry("chat:th-k").loading {
		t.Fatal("expected chat slot loading after shortcut")
	}
	select {
	case <-started:
	case <-time.After(2 * time.Second):
		t.Fatal("server never received request triggered by shortcut")
	}

	// Pressing shortcut again while loading cancels it.
	tt.Key(mods, keyCode)
	tt.Frame()
	if a.poEntry("chat:th-k").loading {
		t.Fatal("expected chat slot loading=false after second shortcut press")
	}

	// Herdr composer shortcut starts and cancels cleanly too.
	s := &hdcState{panes: map[string]*hdcPaneSt{}, drafts: map[string]*hdcDraft{}}
	ps := &hdcPaneSt{key: "h:k1", sel: &hdcSel{Pane: herdr.ChatPane{ID: "k1", Agent: "claude"}}}
	d := s.draft(ps.key)
	d.text = "fix tests"
	d.focus = true
	htt := ui.NewTester(func(c *ui.Context) {
		a.hdcComposer(c, p, s, ps, herdr.ChatState{})
	}, 600, 300)
	htt.Frame()
	htt.Key(mods, keyCode)
	htt.Frame()
	if !a.poEntry("herdr:h:k1").loading {
		t.Fatal("expected herdr slot loading after shortcut")
	}
	htt.Key(mods, keyCode)
	htt.Frame()
	if a.poEntry("herdr:h:k1").loading {
		t.Fatal("expected herdr slot loading=false after second press")
	}

	// Custom rebinding and explicit unassignment are respected.
	a.settingsTree = map[string]any{"keybindings": map[string]any{"optimizePrompt": "Cmd+Alt+O"}}
	tt.Key(mods, keyCode)
	tt.Frame()
	if a.poEntry("chat:th-k").loading {
		t.Fatal("old default key fired after rebinding")
	}
	a.settingsTree = map[string]any{"keybindings": map[string]any{"optimizePrompt": ""}}
	if tip := a.poTipWithShortcut("Optimize prompt"); tip != "Optimize prompt" {
		t.Fatalf("unassigned shortcut should not appear in tooltip, got %q", tip)
	}
}
