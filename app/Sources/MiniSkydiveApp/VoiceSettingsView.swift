import AppKit
import MiniSkydiveKit
import SwiftUI

@MainActor
final class VoiceSettingsModel: ObservableObject {
    enum Phase { case idle, loading, playing, saving }

    @Published var draft = VoicePreferences()
    @Published private(set) var saved = VoicePreferences()
    @Published private(set) var phase = Phase.idle
    @Published private(set) var notice = ""
    @Published private(set) var error = false
    @Published private(set) var defaultStyle = ""
    @Published private(set) var loaded = false

    private let session: SkydiveSessionClient
    private var requestID: String?
    private var timeout: Task<Void, Never>?

    init(session: SkydiveSessionClient) { self.session = session }

    var previewing: Bool { phase == .playing || phase == .loading }
    var dirty: Bool { draft != saved }

    func load(defaultStyle: String) {
        self.defaultStyle = defaultStyle
        if dirty { loaded = !defaultStyle.isEmpty } else { refresh() }
    }

    func refresh() {
        guard phase == .idle, !dirty, !defaultStyle.isEmpty else { return }
        do {
            let current = try VoicePreferences.load(defaultStyle: defaultStyle)
            saved = current
            draft = current
            loaded = true
            clearNotice()
        } catch {
            loaded = false
            finish("无法读取 voice-style.txt，请检查 UTF-8 编码及 8 KiB 大小限制。", failed: true)
        }
    }

    func reset() {
        draft = VoicePreferences(style: defaultStyle)
        clearNotice()
    }

    func clearNotice() {
        guard phase == .idle && loaded else { return }
        notice = ""
        error = false
    }

    func request(preview: Bool) {
        guard loaded, phase == .idle, draft.valid else { return }
        if !preview {
            do {
                guard try VoicePreferences.load(defaultStyle: defaultStyle) == saved else {
                    finish("磁盘上的设置已变化，请点「还原」重新载入。", failed: true)
                    return
                }
            } catch {
                finish("无法读取当前设置，未覆盖原文件。", failed: true)
                return
            }
        }
        let id = UUID().uuidString
        requestID = id
        phase = preview ? .loading : .saving
        error = false
        notice = preview ? "正在生成试听…" : (draft.name != saved.name ? "正在切换音色…" : "正在应用…")
        session.requestVoiceSettings(draft, id: id, preview: preview)
        timeout = Task { @MainActor [weak self] in
            do { try await Task.sleep(nanoseconds: 28_000_000_000) } catch { return }
            guard let self, self.requestID == id else { return }
            self.stopPreview()
            self.finish("请求超时，请检查连接后重试。", failed: true)
        }
    }

    func receive(_ result: VoiceSettingsResult) {
        guard result.id == requestID else { return }
        if result.status == "error" {
            finish(result.message ?? "声音请求失败，请重试。", failed: true)
            return
        }
        if phase == .loading {
            guard result.status == "preview", let data = result.pcm, !data.isEmpty,
                  data.count.isMultiple(of: 2), data.count <= 576_000 else {
                finish("未收到有效的试听音频。", failed: true)
                return
            }
            phase = .playing
            notice = "正在播放试听…"
            session.playVoiceSample(data) { [weak self] message in
                Task { @MainActor in
                    guard let self, self.requestID == result.id else { return }
                    self.session.stopVoiceSample()
                    self.finish(message ?? "试听结束", failed: message != nil)
                }
            }
            return
        }
        guard phase == .saving, ["deferred", "updated", "reconnected"].contains(result.status) else { return }
        var next = draft
        next.style = next.style.trimmingCharacters(in: .whitespacesAndNewlines)
        if next.style.isEmpty { next.style = defaultStyle }
        do {
            try next.save(writeStyle: next.style != saved.style)
            saved = next
            draft = next
            switch result.status {
            case "deferred": finish("已保存，下次连接时生效。")
            case "reconnected": finish("已切换音色并建立新会话。")
            default: finish("已保存并应用，当前对话已保留。")
            }
        } catch {
            finish("当前会话已应用，但本机保存失败，请检查文件权限。", failed: true)
        }
    }

    func stopPreview() {
        guard previewing else { return }
        session.stopVoiceSample(cancelRequest: phase == .loading)
        finish("")
    }

    func disconnected() {
        stopPreview()
        loaded = false
        if phase == .saving { finish("连接中断，未确认保存。", failed: true) }
    }

    func revert() {
        draft = saved
        refresh()
    }

    private func finish(_ message: String, failed: Bool = false) {
        requestID = nil
        timeout?.cancel()
        timeout = nil
        phase = .idle
        error = failed
        notice = message
    }
}

struct VoiceSettingsView: View {
    @ObservedObject var vm: MiniSkydiveViewModel
    @ObservedObject var sound: VoiceSettingsModel

    private var available: Bool {
        guard vm.connection == .connected, BrainLauncher.isLocalURL(vm.parsedWSURL),
              vm.llmDialect == "openai_realtime",
              vm.hasSavedLLMToken, let url = URL(string: vm.llmBaseURL),
              let host = url.host?.lowercased(), ["wss", "https"].contains(url.scheme ?? "") else { return false }
        return host.hasSuffix(".openai.azure.com") || host.hasSuffix(".services.ai.azure.com")
    }

    private var hint: String {
        if vm.connection != .connected { return "正在等待本机服务连接…" }
        if !BrainLauncher.isLocalURL(vm.parsedWSURL) { return "声音设置仅适用于本机后端。" }
        if !available { return "请先在 API & Model 保存 Azure OpenAI Realtime 配置。" }
        if !sound.draft.valid { return "风格提示词不可超过 8192 字节。" }
        if !sound.notice.isEmpty { return sound.notice }
        if !sound.loaded { return "等待声音配置。旧版后端请退出后重开。" }
        if vm.activeTask != nil || vm.isSpeaking { return "请等当前对话结束后再试听或保存。" }
        if sound.draft.name != sound.saved.name { return "换音色将开启新会话，不保留当前对话上下文。" }
        return "仅改语速或风格可保留当前对话。"
    }

    var body: some View {
        let busy = sound.phase != .idle
        let locked = !available || !sound.loaded || !sound.draft.valid || vm.activeTask != nil || vm.isSpeaking
        VStack(spacing: 0) {
            Form {
                Section {
                    HStack(spacing: 10) {
                        Picker("音色", selection: $sound.draft.name) {
                            ForEach(VoicePreferences.names, id: \.self) { voice in
                                Text(voice.capitalized).tag(voice)
                            }
                        }
                        .disabled(busy)
                        Button {
                            if sound.previewing { sound.stopPreview() } else { sound.request(preview: true) }
                        } label: {
                            Label(sound.previewing ? "停止" : "试听",
                                  systemImage: sound.previewing ? "stop.fill" : "speaker.wave.2.fill")
                                .frame(minWidth: 53)
                        }
                        .disabled(!sound.previewing && (locked || busy))
                    }
                    HStack {
                        Text("语速")
                        Slider(value: Binding(get: { sound.draft.speed }, set: {
                            sound.draft.speed = ($0 * 20).rounded() / 20
                        }), in: VoicePreferences.speedRange, step: 0.05)
                            .accessibilityLabel("语速")
                        Button(String(format: "%.2f×", sound.draft.speed)) { sound.draft.speed = 1 }
                            .monospacedDigit()
                            .help("恢复为 1.00×")
                    }
                    .disabled(busy)
                } header: {
                    Label("语音回复", systemImage: "waveform")
                } footer: {
                    Text("试听会用独立的 Azure 会话朗读示例，可能产生少量费用。")
                }

                Section {
                    TextEditor(text: $sound.draft.style)
                        .font(.system(size: 13))
                        .lineSpacing(3)
                        .scrollContentBackground(.hidden)
                        .frame(minHeight: 112, idealHeight: 132, maxHeight: 150)
                        .disabled(busy || !sound.loaded)
                        .accessibilityLabel("声音风格提示词")
                } header: {
                    HStack {
                        Text("声音风格提示词")
                        Spacer()
                        Text("\(sound.draft.style.utf8.count) / 8192 字节")
                            .font(.caption).monospacedDigit()
                            .foregroundStyle(sound.draft.valid ? Color.secondary : Color.red)
                    }
                } footer: {
                    Text("可以指定语气、称呼和停顿。提示词会发给 Azure，留空使用内置风格。")
                }
            }
            .formStyle(.grouped)
            Divider()
            VStack(alignment: .leading, spacing: 10) {
                Text(hint)
                    .font(.callout)
                    .foregroundStyle(sound.error || !sound.draft.valid ? Color.red : Color.secondary)
                    .lineLimit(2)
                HStack {
                    Button("恢复默认") { sound.reset() }.disabled(busy || !sound.loaded)
                    Spacer()
                    Button("还原") { sound.revert() }.disabled(busy || !sound.dirty)
                    Button("保存并应用") { sound.request(preview: false) }
                        .buttonStyle(.borderedProminent)
                        .disabled(locked || busy || !sound.dirty)
                }
            }.padding(.horizontal, 20).padding(.vertical, 12)
        }
        .background(Color(nsColor: .windowBackgroundColor))
        .onAppear { sound.refresh() }
        .onChange(of: sound.draft) { _ in sound.clearNotice() }
        .onDisappear { sound.stopPreview() }
        .onChange(of: vm.isSpeaking) { speaking in if speaking { sound.stopPreview() } }
        .onChange(of: vm.activeTask?.id) { id in if id != nil { sound.stopPreview() } }
        .onReceive(NotificationCenter.default.publisher(for: NSWindow.willCloseNotification)) { note in
            if (note.object as? NSWindow)?.title == "MiniSkydive Settings" { sound.stopPreview() }
        }
    }
}
