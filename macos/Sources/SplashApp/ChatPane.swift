import SwiftUI
import WebKit

/// One saved conversation as the page reports it: the id its history menu
/// opens and the title it shows.
struct ChatSummary: Identifiable, Equatable {
    let id: String
    let title: String
}

/// The state the embedded page posts back, and the calls the app makes into
/// it. The page owns the conversations and the stream; this only mirrors what
/// the native header shows and asks for an action by id.
@MainActor
final class ChatBridge: ObservableObject {
    @Published private(set) var recents: [ChatSummary] = []
    @Published private(set) var title = ""
    @Published private(set) var activeID: String?
    @Published private(set) var running = false
    @Published private(set) var canUndo = false
    /// Why the embedded page is not showing, when a load gave up: the pane
    /// offers a retry and the log instead of leaving a blank surface.
    @Published private(set) var loadFailure: String?

    weak var webView: WKWebView?

    func loading() {
        if loadFailure != nil { loadFailure = nil }
    }

    func failed(_ message: String) {
        loadFailure = message
    }

    func apply(_ payload: [String: Any]) {
        guard payload["type"] as? String == "state" else { return }
        let title = payload["title"] as? String ?? ""
        let activeID = payload["active"] as? String
        let running = payload["running"] as? Bool ?? false
        let canUndo = payload["canUndo"] as? Bool ?? false
        let rows = payload["recents"] as? [[String: Any]] ?? []
        let recents: [ChatSummary] = rows.compactMap { row in
            guard let id = row["id"] as? String, let title = row["title"] as? String
            else { return nil }
            return ChatSummary(id: id, title: title)
        }
        // The page posts its state whenever it changes, and repeats what the
        // band already shows between changes: assign only what differs, so a
        // streamed reply's frames do not publish the same history each time.
        if self.title != title { self.title = title }
        if self.activeID != activeID { self.activeID = activeID }
        if self.running != running { self.running = running }
        if self.canUndo != canUndo { self.canUndo = canUndo }
        if self.recents != recents { self.recents = recents }
    }

    func open(_ id: String) { run("window.splash && window.splash.open(\(Self.quoted(id)))") }
    func newChat() { run("window.splash && window.splash.newChat()") }
    func clearHistory() { run("window.splash && window.splash.clearHistory()") }
    func undoClear() { run("window.splash && window.splash.undoClear()") }

    private func run(_ script: String) {
        webView?.evaluateJavaScript(script, completionHandler: nil)
    }

    /// A Swift string as a JavaScript string literal, quotes and all.
    private static func quoted(_ value: String) -> String {
        guard let data = try? JSONSerialization.data(withJSONObject: [value]),
              let encoded = String(data: data, encoding: .utf8)
        else { return "\"\"" }
        return String(encoded.dropFirst().dropLast())
    }
}

/// The conversation, as its own tab: the server's own chat page in embed mode,
/// under one native band that holds the history, a new chat, and clearing it.
struct ChatPane: View {
    @EnvironmentObject private var model: AppModel
    @Environment(\.colorScheme) private var colorScheme
    @StateObject private var bridge = ChatBridge()
    @State private var reloadToken = 0
    @State private var undoVisible = false

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 8) {
                conversationTitle
                if bridge.running {
                    ProgressView()
                        .controlSize(.mini)
                        .padding(.leading, 2)
                    if model.live.weightsRestoring {
                        Text(L10n.string("chat.restoring"))
                            .font(.system(size: 9.5, weight: .medium))
                            .foregroundStyle(SplashPalette.amber)
                            .lineLimit(1)
                    }
                }
                Spacer(minLength: 8)
                if let tokens = model.contextTokens, model.phase == .ready {
                    Text(L10n.format("context.tokens", tokens.formatted()))
                        .font(.system(size: 9, weight: .medium, design: .monospaced))
                        .foregroundStyle(SplashPalette.faint)
                        .lineLimit(1)
                }
                iconButton("square.and.pencil") {
                    bridge.newChat()
                }
                .disabled(model.phase != .ready || bridge.running)
                iconButton("trash") {
                    bridge.clearHistory()
                }
                .disabled(bridge.recents.isEmpty || bridge.running)
                iconButton("safari") {
                    model.openInBrowser()
                }
                .disabled(model.phase != .ready)
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 9)
            .background {
                // A flat translucent wash, not a Material: the header sits
                // over the conversation for the chat's whole life, and a
                // backdrop blur under it would re-sample the web view's
                // scene every frame.
                ZStack {
                    Rectangle().fill(SplashPalette.surface.opacity(0.72))
                    LinearGradient(
                        colors: [
                            SplashPalette.cyan.opacity(0.08),
                            SplashPalette.canvas.opacity(0.10),
                        ],
                        startPoint: .leading,
                        endPoint: .trailing
                    )
                }
            }
            .overlay(alignment: .bottom) {
                Rectangle()
                    .fill(SplashPalette.border.opacity(0.35))
                    .frame(height: 1)
            }

            if undoVisible {
                undoBar
                    .transition(.move(edge: .top).combined(with: .opacity))
            }

            HStack(spacing: 0) {
                historyColumn
                    .frame(width: 230)
                Rectangle().fill(SplashPalette.border.opacity(0.65)).frame(width: 1)
                content
            }
        }
        .background(SplashPalette.canvas)
        .animation(.easeOut(duration: 0.16), value: undoVisible)
        .onChange(of: model.phase) { _, phase in
            if phase == .ready {
                bridge.loading()
                reloadToken += 1
            }
        }
        .onChange(of: bridge.canUndo) { _, canUndo in
            undoVisible = canUndo
        }
        .task(id: bridge.canUndo) {
            guard bridge.canUndo else { return }
            try? await Task.sleep(for: .seconds(10))
            guard !Task.isCancelled else { return }
            undoVisible = false
        }
    }

    /// The selected conversation title; switching sessions happens in the
    /// persistent history column below.
    private var conversationTitle: some View {
        HStack(spacing: 7) {
            Image(systemName: "bubble.left.and.bubble.right")
                .font(.system(size: 11, weight: .semibold))
                .foregroundStyle(SplashPalette.mint)
            Text(bridge.title.isEmpty ? L10n.string("chat.new") : bridge.title)
                .font(.system(size: 12.5, weight: .semibold))
                .lineLimit(1)
                .truncationMode(.middle)
        }
        .padding(.horizontal, 9)
        .padding(.vertical, 4)
        .frame(maxWidth: 310, alignment: .leading)
    }

    private var historyColumn: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text(L10n.string("chat.history")).font(.system(size: 13, weight: .semibold))
                Spacer()
                Button { bridge.newChat() } label: { Image(systemName: "plus") }.buttonStyle(.borderless).disabled(model.phase != .ready || bridge.running)
            }
            if bridge.recents.isEmpty {
                Text(L10n.string("chat.no_history")).font(.system(size: 11)).foregroundStyle(SplashPalette.muted).padding(.top, 8)
                Spacer()
            } else {
                ScrollView {
                    VStack(spacing: 4) {
                        ForEach(bridge.recents) { chat in
                            Button { bridge.open(chat.id) } label: {
                                HStack(spacing: 8) {
                                    Image(systemName: "bubble.left").foregroundStyle(SplashPalette.mint)
                                    Text(chat.title).font(.system(size: 11, weight: .medium)).lineLimit(2).multilineTextAlignment(.leading)
                                    Spacer(minLength: 0)
                                }
                                .padding(9).frame(maxWidth: .infinity, alignment: .leading)
                                .background(bridge.activeID == chat.id ? SplashPalette.mint.opacity(0.14) : Color.clear, in: RoundedRectangle(cornerRadius: 8))
                            }.buttonStyle(.plain).disabled(bridge.running)
                        }
                    }
                }
                Spacer(minLength: 0)
            }
            Divider()
            Button(role: .destructive) { bridge.clearHistory() } label: { Label(L10n.string("chat.clear"), systemImage: "trash") }
                .buttonStyle(.borderless).disabled(bridge.recents.isEmpty || bridge.running)
            if undoVisible {
                Button(L10n.string("chat.undo")) { bridge.undoClear(); undoVisible = false }
                    .buttonStyle(.borderless)
            }
        }
        .padding(12).frame(maxHeight: .infinity, alignment: .topLeading).background(SplashPalette.surface.opacity(0.7))
    }

    private var undoBar: some View {
        HStack(spacing: 7) {
            Image(systemName: "checkmark.circle.fill")
                .foregroundStyle(.green)
            Text(L10n.string("chat.cleared"))
                .lineLimit(1)
            Spacer(minLength: 8)
            Button(L10n.string("chat.undo")) {
                bridge.undoClear()
                undoVisible = false
            }
            .buttonStyle(.borderless)
            .font(.caption.weight(.semibold))
        }
        .font(.caption)
        .padding(.horizontal, Theme.pagePadding)
        .padding(.vertical, 7)
        .background(Color.green.opacity(0.09))
    }

    /// A page that could not load: the reason, one way to try again, and the
    /// server's log where the cause usually is. A blank pane that only tries
    /// silently leaves the user with nothing to act on.
    private func loadFailure(_ message: String) -> some View {
        VStack(spacing: 12) {
            ZStack {
                Circle()
                    .fill(SplashPalette.amber.opacity(0.16))
                    .frame(width: 64, height: 64)
                Image(systemName: "exclamationmark.triangle")
                    .font(.system(size: 25, weight: .light))
                    .foregroundStyle(SplashPalette.amber)
            }
            Text(L10n.string("chat.load_failed.title"))
                .font(.system(size: 16, weight: .semibold, design: .rounded))
            Text(message)
                .font(.caption)
                .foregroundStyle(.secondary)
                .multilineTextAlignment(.center)
                .lineLimit(3)
                .frame(maxWidth: 340)
            HStack(spacing: 8) {
                Button {
                    bridge.loading()
                    reloadToken += 1
                } label: {
                    Text(L10n.string("chat.load_failed.retry"))
                        .font(.system(size: 12.5, weight: .semibold))
                        .foregroundStyle(.white)
                        .padding(.horizontal, 16)
                        .padding(.vertical, 7)
                        .background(SplashPalette.accentFill, in: Capsule())
                }
                .buttonStyle(.plain)
                Button(L10n.string("chat.load_failed.log")) {
                    NotificationCenter.default.post(name: .showLog, object: nil)
                }
                .buttonStyle(.plain)
                .font(.system(size: 12.5, weight: .semibold))
                .foregroundStyle(SplashPalette.cyan)
            }
            .padding(.top, 4)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    @ViewBuilder private var content: some View {
        if model.phase == .ready, let url = model.chatEmbedURL {
            if let failure = bridge.loadFailure {
                loadFailure(failure)
            } else {
                WebChat(
                    url: url,
                    reloadToken: reloadToken,
                    bridge: bridge,
                    dark: colorScheme == .dark
                )
            }
        } else if model.phase == .starting || model.phase == .stopping {
            VStack(spacing: 14) {
                if model.phase == .starting {
                    LoadingProgressPanel(progress: model.loadingProgress)
                        .frame(maxWidth: 420)
                } else {
                    ProgressView()
                    Text(model.statusText)
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }
            }
            .padding(24)
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        } else {
            PaneEmpty(
                title: L10n.string("chat.empty.title"),
                systemImage: "bubble.left.and.bubble.right",
                actionTitle: model.canStart ? L10n.string("start") : nil,
                action: model.canStart ? { model.start() } : nil
            )
        }
    }

    private func iconButton(_ systemImage: String, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            Image(systemName: systemImage)
                .font(.system(size: 12, weight: .medium))
                .frame(width: 24, height: 22)
                .contentShape(Rectangle())
        }
        .buttonStyle(.borderless)
    }
}

/// A `WKWebView` kept out of SwiftUI's layout changes: it loads once per port
/// and reloads only when the app asks it to.
private struct WebChat: NSViewRepresentable {
    let url: URL
    let reloadToken: Int
    let bridge: ChatBridge
    let dark: Bool

    func makeCoordinator() -> Coordinator { Coordinator(bridge: bridge) }

    func makeNSView(context: Context) -> WKWebView {
        let configuration = WKWebViewConfiguration()
        configuration.websiteDataStore = .default()
        configuration.userContentController.add(context.coordinator, name: "splash")
        let view = WKWebView(frame: .zero, configuration: configuration)
        view.navigationDelegate = context.coordinator
        view.underPageBackgroundColor = .clear
        view.allowsMagnification = false
        view.allowsBackForwardNavigationGestures = false
        view.setValue(false, forKey: "drawsBackground")
        view.appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
        bridge.webView = view
        context.coordinator.loadedURL = url
        context.coordinator.loadedToken = reloadToken
        view.load(URLRequest(url: url))
        return view
    }

    func updateNSView(_ view: WKWebView, context: Context) {
        bridge.webView = view
        let appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
        if view.appearance?.name != appearance?.name {
            view.appearance = appearance
        }
        guard context.coordinator.loadedURL != url
                || context.coordinator.loadedToken != reloadToken else { return }
        context.coordinator.loadedURL = url
        context.coordinator.loadedToken = reloadToken
        // A new load, from a retry or a restarted server, gets the full
        // retry budget: the previous attempt's failures are spent.
        context.coordinator.retries = 0
        context.coordinator.failure = nil
        view.load(URLRequest(url: url))
    }

    static func dismantleNSView(_ view: WKWebView, coordinator: Coordinator) {
        view.configuration.userContentController.removeScriptMessageHandler(forName: "splash")
        view.navigationDelegate = nil
    }

    @MainActor
    final class Coordinator: NSObject, WKNavigationDelegate, WKScriptMessageHandler {
        let bridge: ChatBridge
        var loadedURL: URL?
        var loadedToken = 0
        /// The server may still be opening its port when the first request
        /// goes out; two quiet retries turn a blank pane into the page.
        var retries = 0
        /// The last load error the retries could not clear.
        var failure: String?

        init(bridge: ChatBridge) {
            self.bridge = bridge
        }

        func userContentController(
            _ controller: WKUserContentController,
            didReceive message: WKScriptMessage
        ) {
            guard let payload = message.body as? [String: Any] else { return }
            bridge.apply(payload)
        }

        func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
            retries = 0
            failure = nil
            bridge.loading()
        }

        func webView(
            _ webView: WKWebView,
            didFailProvisionalNavigation navigation: WKNavigation!,
            withError error: Error
        ) {
            retry(webView, error: error)
        }

        func webView(_ webView: WKWebView, didFail navigation: WKNavigation!, withError error: Error) {
            retry(webView, error: error)
        }

        private func retry(_ webView: WKWebView, error: Error) {
            failure = error.localizedDescription
            guard retries < 2, let url = loadedURL else {
                // Every attempt failed: say why, so the pane is not a blank
                // surface the user has to guess about.
                bridge.failed(failure ?? error.localizedDescription)
                return
            }
            retries += 1
            DispatchQueue.main.asyncAfter(deadline: .now() + 0.7) { [weak webView] in
                webView?.load(URLRequest(url: url))
            }
        }

        /// The chat is the page; every other link belongs to the browser.
        func webView(
            _ webView: WKWebView,
            decidePolicyFor action: WKNavigationAction,
            decisionHandler: @escaping (WKNavigationActionPolicy) -> Void
        ) {
            guard let url = action.request.url, let host = url.host()?.lowercased() else {
                decisionHandler(.allow)
                return
            }
            if host == "127.0.0.1" || host == "localhost" {
                decisionHandler(.allow)
            } else {
                NSWorkspace.shared.open(url)
                decisionHandler(.cancel)
            }
        }
    }
}
