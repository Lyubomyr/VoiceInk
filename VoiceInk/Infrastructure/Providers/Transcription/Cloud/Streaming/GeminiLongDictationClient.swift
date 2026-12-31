import Foundation
import LLMkit

/// Gemini live dictation that survives dropped connections and Google's 10-minute session limit.
///
/// Same interface as `LLMkit.GeminiStreamingClient`. One dictation runs over as many connections as it needs:
/// - near the limit it moves to a new connection in a quiet moment;
/// - after a drop it opens a new connection, and the audio Gemini had not confirmed yet is transcribed as a file;
/// - with no speech at all it finishes at once with an empty text.
///
/// `commit()` ends the dictation and the whole transcript arrives on `finalizationEvents`. That stream finishes
/// without a value if some audio could not be transcribed, so the full recording is used instead.
final class GeminiLongDictationClient: Sendable {
    let transcriptionEvents: AsyncStream<LLMkit.StreamingTranscriptionEvent>
    let finalizationEvents: AsyncStream<String>
    let session: GeminiLongDictation

    init(log: @escaping @Sendable (String) -> Void = { _ in }) {
        let events = AsyncStream.makeStream(of: LLMkit.StreamingTranscriptionEvent.self)
        let finals = AsyncStream.makeStream(of: String.self)
        transcriptionEvents = events.stream
        finalizationEvents = finals.stream
        session = GeminiLongDictation(events: events.continuation, finals: finals.continuation, log: log)
    }

    deinit {
        let session = session
        Task { await session.disconnect() }
    }

    func connect(apiKey: String, model: String, language: String?, customVocabulary: [String]) async throws {
        try await session.connect(apiKey: apiKey, model: model, language: language, vocabulary: customVocabulary)
    }

    func sendAudioChunk(_ data: Data) async throws { await session.send(data) }
    func commit() async throws { try await session.commit() }
    func disconnect() async { await session.disconnect() }
}

/// Runs one spoken dictation over as many Gemini live connections as it needs.
actor GeminiLongDictation {
    /// A stretch of the dictation handled by one connection. Offsets are bytes from the start of the dictation.
    private final class Part {
        let start: Int
        var end: Int?
        var connection: GeminiLiveConnection?
        var connectionID: UUID?
        var sent: Int
        /// Gemini has given the final text of everything before this offset.
        var confirmed: Int
        var confirmedTexts: [String] = []
        /// Each spoken phrase gets a final text and an end offset. A busy server sends the offset well before the text,
        /// so audio counts as confirmed only when both are here.
        var pendingTexts: [String] = []
        var pendingEnds: [Int] = []
        var phrasesWithoutText = 0
        var interim = ""
        /// The live text after `confirmed` at the moment the connection failed. It misses the last words.
        var draft = ""
        /// Gemini reported speech or text at least once.
        var heardSpeech = false
        var isLost = false
        var limitReached = false
        var isPumping = false
        var openedAt = ContinuousClock.now
        var lastEventAt = ContinuousClock.now

        init(start: Int) {
            self.start = start
            sent = start
            confirmed = start
        }

        var texts: [String] { confirmedTexts + pendingTexts }
        var isWaitingForText: Bool { phrasesWithoutText > 0 || !interim.isEmpty }

        func confirmFinishedPhrases() {
            while !pendingTexts.isEmpty, !pendingEnds.isEmpty {
                confirmedTexts.append(pendingTexts.removeFirst())
                confirmed = max(confirmed, pendingEnds.removeFirst())
            }
        }
        var liveText: String { GeminiLongDictation.joined(texts + [interim]) }

        /// Stops using the live connection. An unfinished text would be transcribed twice: its audio is after `confirmed`.
        func lose() {
            isLost = true
            draft = GeminiLongDictation.joined(pendingTexts + [interim])
            pendingTexts = []
        }
    }

    private static let bytesPerSecond = 32_000  // 16 kHz mono PCM16.
    /// Google ends a session after 10 minutes. From here on the first quiet moment is used to move on.
    private let moveOnAfter: Double
    private static let forceMoveOnAfter: Double = 60
    private static let finalTimeout: Double = 8
    private static let repeatedSeconds = 20
    /// Google takes requests up to 20 MB, and base64 adds a third. Longer audio is uploaded as a file.
    private static let inlineBytes = 10_000_000
    private static let secondRequestAfter: Double = 2.5
    private static let silenceTimeout: Double = 10
    /// The live text has about one word in twenty different from the final one, so the whole piece gets this time first.
    private static let wholePieceTime: Double = 2
    #if LIVE_TEST
        nonisolated(unsafe) static var tailSeconds = 10.0
    #else
        private static let tailSeconds = 10.0
    #endif
    private static let pingInterval: Double = 5

    private let events: AsyncStream<LLMkit.StreamingTranscriptionEvent>.Continuation
    private let finals: AsyncStream<String>.Continuation
    private let log: @Sendable (String) -> Void

    private var apiKey = ""
    private var batchModel = ""
    private var language: String?
    private var vocabulary: [String] = []
    private var setup = ""

    private var audio = Data()
    private var levels: [Double] = []  // Loudness of each 100 ms.
    private var parts: [Part] = []
    private var results: [Task<String, Error>] = []
    private var reconnecting: Task<Void, Never>?
    private var pinging: Task<Void, Never>?
    private var isCommitting = false
    private var ended = false

    init(
        events: AsyncStream<LLMkit.StreamingTranscriptionEvent>.Continuation,
        finals: AsyncStream<String>.Continuation,
        moveOnAfter: Double = 480,
        log: @escaping @Sendable (String) -> Void
    ) {
        self.events = events
        self.finals = finals
        self.moveOnAfter = moveOnAfter
        self.log = { log(String($0.prefix(300))) }
    }

    // MARK: - Dictation

    func connect(apiKey: String, model: String, language: String?, vocabulary: [String]) async throws {
        guard !ended, parts.isEmpty else { throw LLMKitError.networkError("Session is already used.") }
        self.apiKey = apiKey
        self.language = language
        self.vocabulary = vocabulary
        batchModel = model.lowercased().replacingOccurrences(of: "-live", with: "")
        setup = try GeminiLiveConnection.setupMessage(batchModel: batchModel, language: language, vocabulary: vocabulary)

        let part = Part(start: 0)
        do {
            part.connection = try await open(part)
            guard !ended else { throw CancellationError() }
            parts.append(part)
        } catch {
            guard !ended, !Task.isCancelled else {
                await part.connection?.close()
                throw CancellationError()
            }
            log("first connection failed, trying again while recording: \(error)")
            startPart(at: 0)
        }
        startPinging()
        events.yield(.sessionStarted)
        await pump(part)
    }

    /// Never throws: audio is kept here, so a broken connection loses nothing.
    func send(_ chunk: Data) async {
        guard !ended, !isCommitting else { return }
        audio.append(chunk)
        measureLevels()
        guard let part = parts.last else { return }
        await pump(part)
        if shouldMoveOn(from: part) { moveOn(from: part) }
    }

    func commit() async throws {
        guard !ended, let part = parts.last else { throw LLMKitError.networkError("Not connected to Gemini.") }
        isCommitting = true
        reconnecting?.cancel()
        close(part, at: audio.count)
        do {
            var texts: [String] = []
            for result in results { texts.append(try await result.value) }
            guard !ended else { return }
            var text = ""
            for (index, next) in texts.enumerated() {
                // After a drop the audio is repeated from the last confirmed moment, which can be behind the text.
                let isRepeated = index > 0 && parts[index - 1].isLost
                text = Self.joined([text, isRepeated ? Self.withoutRepeat(of: text, in: next) : next])
            }
            events.yield(.committed(text: text))
            finals.yield(text)
            log("finished parts=\(parts.count) seconds=\(audio.count / Self.bytesPerSecond) chars=\(text.count)")
        } catch {
            log("could not transcribe every part, the full recording is needed: \(error)")
            events.yield(.error(error.localizedDescription))
        }
        end()
    }

    func disconnect() { end() }

    #if LIVE_TEST
        private var realKey = ""
        func dropConnection() async { await parts.last?.connection?.kill() }
        func setOffline(_ offline: Bool) async {
            if offline { realKey = apiKey; apiKey = "broken"; await dropConnection() } else { apiKey = realKey }
        }
        var partCount: Int { parts.count }
        /// The text with this number is held back and comes together with the next one, as Gemini sometimes does.
        private var mergedFinal = 0
        private var finalCount = 0
        private var heldText: String?
        func mergeFinal(_ number: Int) { mergedFinal = number }
    #endif

    private func end() {
        guard !ended else { return }
        ended = true
        reconnecting?.cancel()
        pinging?.cancel()
        for result in results { result.cancel() }
        for part in parts { if let connection = part.connection { Task { await connection.close() } } }
        audio = Data()
        events.finish()
        finals.finish()
    }

    // MARK: - Parts

    private func open(_ part: Part) async throws -> GeminiLiveConnection {
        let id = UUID()
        part.connectionID = id
        let connection = GeminiLiveConnection { [weak self] event in await self?.received(event, from: id) }
        try await connection.connect(apiKey: apiKey, setup: setup)
        return connection
    }

    /// Sends the part's audio that has not been sent yet. After a reconnect that is faster than real time.
    private func pump(_ part: Part) async {
        guard !part.isPumping else { return }
        part.isPumping = true
        defer { part.isPumping = false }
        while !ended, !part.isLost, let connection = part.connection {
            let limit = part.end ?? audio.count
            guard part.sent < limit else { return }
            let next = min(part.sent + Self.bytesPerSecond / 5, limit)
            let chunk = audio.subdata(in: part.sent..<next)
            part.sent = next
            do {
                try await connection.send(chunk)
            } catch {
                lost(part, error.localizedDescription)
            }
        }
    }

    /// No more audio for this part. Its text arrives in `results`.
    private func close(_ part: Part, at end: Int) {
        guard part.end == nil else { return }
        part.end = end
        results.append(Task { try await self.finish(part) })
    }

    private func moveOn(from part: Part) {
        log("moving to a new connection at \(audio.count / Self.bytesPerSecond) s")
        close(part, at: audio.count)
        startPart(at: audio.count)
    }

    private func startPart(at start: Int) {
        var part = Part(start: start)
        parts.append(part)
        reconnecting?.cancel()
        reconnecting = Task {
            var delay = 0.5
            while !Task.isCancelled, !ended {
                do {
                    let connection = try await open(part)
                    guard !Task.isCancelled, !ended, !part.isLost else { return await connection.close() }
                    if audio.count - part.start > 2 * Self.repeatedSeconds * Self.bytesPerSecond {
                        part = splitBacklog(of: part)
                    }
                    part.connection = connection
                    part.openedAt = .now
                    log("connected again, \((audio.count - part.start) / Self.bytesPerSecond) s of audio to catch up")
                    await pump(part)
                    return
                } catch {
                    log("could not reconnect: \(error)")
                    try? await Task.sleep(for: .seconds(delay))
                    delay = min(delay * 2, 8)
                }
            }
        }
    }

    /// After a long outage the missed audio goes as a file, and the connection gets only the last seconds.
    private func splitBacklog(of part: Part) -> Part {
        let cut = quietestOffset(from: audio.count - Self.repeatedSeconds * Self.bytesPerSecond, to: audio.count)
        let next = Part(start: cut)
        next.connectionID = part.connectionID
        part.connectionID = nil
        part.isLost = true
        close(part, at: cut)
        parts.append(next)
        return next
    }

    private func lost(_ part: Part, _ reason: String) {
        guard !ended, !part.isLost else { return }
        part.lose()
        if let connection = part.connection { Task { await connection.close() } }
        log("connection lost at \(audio.count / Self.bytesPerSecond) s, confirmed up to \(part.confirmed / Self.bytesPerSecond) s: \(reason)")
        guard part.end == nil, !isCommitting else { return }

        // Sending again is fast, so the new connection repeats the last seconds. Older audio goes as a file.
        let repeated = audio.count - Self.repeatedSeconds * Self.bytesPerSecond
        let cut = part.confirmed >= repeated ? part.confirmed : quietestOffset(from: repeated, to: audio.count)
        close(part, at: cut)
        startPart(at: cut)
    }

    /// The text of a closed part: from the live connection, and from the recording where the connection failed.
    private func finish(_ part: Part) async throws -> String {
        if part.connection != nil, !part.isLost {
            await pump(part)
            while part.isPumping { try await Task.sleep(for: .milliseconds(10)) }
        }
        if let connection = part.connection, !part.isLost, await confirmEverything(in: part, connection) {
            await connection.close()
            part.interim = ""
            return Self.joined(part.texts)
        }
        try Task.checkCancellation()
        // A connection that worked to the end and never reported speech: a file without text only confirms it.
        let heardNothing = part.connection != nil && !part.isLost && !part.heardSpeech
        if !part.isLost { part.lose() }
        if let connection = part.connection { await connection.close() }
        guard !ended else { throw CancellationError() }

        defer { part.interim = "" }  // The preview keeps the live text until the final one is here.
        let end = part.end ?? audio.count
        let heardSpeech = part.isWaitingForText
        // A room without speech measures 10–30, speech 200–800.
        guard loudSeconds(from: part.confirmed, to: end, above: 50) >= 0.2 else {
            return Self.joined(part.confirmedTexts)
        }
        let piece = audio.subdata(in: part.confirmed..<end)
        log("transcribing \(piece.count / Self.bytesPerSecond) s from the recording")
        // The speech Gemini heard can be outside this piece, which may hold just a pause.
        let expectsText = !heardNothing && ((heardSpeech && loudSeconds(from: part.confirmed, to: end, above: 100) >= 0.5)
            || loudSeconds(from: part.confirmed, to: end, above: 200) >= 5)
        let text = try await transcribe(
            piece, expectsText: expectsText, limit: heardNothing ? Self.silenceTimeout : nil,
            draft: isCommitting && part === parts.last ? part.draft : "")
        part.confirmedTexts.append(Self.withoutRepeat(of: Self.joined(part.confirmedTexts), in: text))
        return Self.joined(part.confirmedTexts)
    }

    /// Asks Gemini for the rest of the text. Returns false when it did not come.
    private func confirmEverything(in part: Part, _ connection: GeminiLiveConnection) async -> Bool {
        do { try await connection.endAudio() } catch { return false }
        let start = ContinuousClock.now
        let end = part.end ?? audio.count
        let isQuiet = loudSeconds(from: part.confirmed, to: end, above: 200) < 0.2
        while !Task.isCancelled, !ended, !part.isLost {
            let waited = (ContinuousClock.now - start) / .seconds(1)
            if part.isWaitingForText {
                if waited > Self.finalTimeout { return false }
                // Gemini can put two phrases into one text, and then the second text never comes.
                // Nothing on the way for a second: the recording itself decides.
                let quiet = min(waited, (ContinuousClock.now - part.lastEventAt) / .seconds(1))
                if part.interim.isEmpty, quiet > 1 { return false }
            } else {
                if part.confirmed >= end - Self.bytesPerSecond / 10 { return true }
                // Gemini reports speech within 0.3 s, even a single word. After this wait there is none.
                if waited > (isQuiet ? 0.7 : 1) {
                    // Sound without text can be words Gemini has not reached yet: the recording itself decides.
                    return loudSeconds(from: part.confirmed, to: end, above: 200) < 1
                }
            }
            try? await Task.sleep(for: .milliseconds(20))
        }
        return false
    }

    /// Keeps trying while the dictation goes on, so a long outage costs nothing if it ends before the stop.
    private func transcribe(_ pcm: Data, expectsText: Bool, limit: Double?, draft: String) async throws -> String {
        var attemptsAfterStop = 0
        while true {
            if isCommitting { attemptsAfterStop += 1 }
            do {
                return pcm.count <= Self.inlineBytes ? try await firstText(pcm, limit: limit, draft: draft) : try await transcribeFile(pcm)
            } catch {
                try Task.checkCancellation()
                // Gemini answers a recording without speech with no text at all.
                if !expectsText, let empty = error as? LLMKitError {
                    switch empty {
                    case .noResultReturned, .decodingError: return ""
                    default: break
                    }
                }
                log("piece of the recording failed: \(error)")
                if attemptsAfterStop >= 2 { throw error }
                // Stops waiting as soon as the user finishes the dictation.
                for _ in 0..<(isCommitting ? 10 : 50) {
                    try await Task.sleep(for: .milliseconds(100))
                    if isCommitting, attemptsAfterStop == 0 { break }
                }
            }
        }
    }

    /// Audio inside the request usually answers in 1–2 s but sometimes hangs for 5–30 s. An uploaded file takes 4–6 s
    /// and rarely hangs. Both start at once, a late answer brings one more request, and the first answer wins.
    /// With a live text (`draft`) the last seconds are asked for too: when the whole piece is late, they complete it.
    private func firstText(_ pcm: Data, limit: Double?, draft: String) async throws -> String {
        let (answers, answer) = AsyncStream.makeStream(of: Result<String, Error>.self)
        func start(after delay: Double = 0, _ request: @escaping @Sendable () async throws -> String) -> Task<Void, Never> {
            Task {
                do {
                    try await Task.sleep(for: .seconds(delay))
                    answer.yield(.success(try await request()))
                } catch { answer.yield(.failure(error)) }
            }
        }
        var inline = [start { try await self.transcribeInline(pcm) }]
        if let tail = tail(of: pcm, draft: draft) {
            let ready = ContinuousClock.now + .seconds(Self.wholePieceTime)
            func complete(after delay: Double = 0, _ request: @escaping @Sendable () async throws -> String) -> Task<Void, Never> {
                start(after: delay) {
                    let text = try await self.completed(draft, with: request())
                    try await Task.sleep(until: ready)
                    return text
                }
            }
            inline += [
                complete { try await self.transcribeInline(tail) },
                complete { try await self.transcribeLive(tail) },
                complete(after: Self.secondRequestAfter) { try await self.transcribeLive(tail) },
            ]
        } else {
            inline.append(start(after: Self.secondRequestAfter) { try await self.transcribeInline(pcm) })
            if limit == nil { inline.append(start { try await self.transcribeLive(pcm) }) }
        }
        // Google can take 20–40 s to say that there is no speech. The live connection already said so.
        let timer = limit.map { start(after: $0) { throw LLMKitError.noResultReturned } }
        // Never cancelled: it deletes its upload at the end.
        _ = start { try await self.transcribeFile(pcm) }
        defer { for task in inline + [timer].compactMap({ $0 }) { task.cancel() } }

        var failures = 0
        for await result in answers {
            switch result {
            case .success(let text): return text
            case .failure(let error):
                failures += 1
                // An answer without text is an answer too.
                if case LLMKitError.noResultReturned = error { throw error }
                if failures == inline.count + 1 { throw error }
            }
        }
        throw CancellationError()
    }

    /// The last seconds of the recording from a quiet moment, or nil when the whole piece is about as short.
    private func tail(of pcm: Data, draft: String) -> Data? {
        let length = Int(Self.tailSeconds * Double(Self.bytesPerSecond))
        guard !draft.isEmpty, pcm.count > length + 5 * Self.bytesPerSecond else { return nil }
        let end = audio.count
        return audio.subdata(in: quietestOffset(from: end - length - Self.bytesPerSecond, to: end - length + Self.bytesPerSecond)..<end)
    }

    /// The live text with its end taken from the recording.
    private func completed(_ draft: String, with end: String) throws -> String {
        guard let text = Self.glued(draft, end) else {
            log("the live text and the last seconds do not meet, waiting for the whole piece")
            throw LLMKitError.networkError("The live text ends too early.")
        }
        log("live text completed with the last seconds")
        return text
    }

    /// Sends a piece through its own live connection, faster than real time. That has a separate quota: it works when
    /// Google refuses recordings for the rest of the day (300 requests on the free tier).
    private func transcribeLive(_ pcm: Data) async throws -> String {
        let (events, event) = AsyncStream.makeStream(of: GeminiLiveConnection.Event.self)
        let connection = GeminiLiveConnection { event.yield($0) }
        try await connection.connect(apiKey: apiKey, setup: setup)
        let timer = Task {
            try await Task.sleep(for: .seconds(Self.finalTimeout + Double(pcm.count / Self.bytesPerSecond) / 5))
            event.finish()
        }
        defer {
            timer.cancel()
            Task { await connection.close() }
        }
        for start in stride(from: 0, to: pcm.count, by: Self.bytesPerSecond / 5) {
            try await connection.send(pcm.subdata(in: start..<min(start + Self.bytesPerSecond / 5, pcm.count)))
        }
        try await connection.endAudio()

        var texts: [String] = []
        var phrasesWithoutText = 0
        var isAtEnd = false
        for await event in events {
            switch event {
            case .speechStarted: phrasesWithoutText += 1
            case .final(let text):
                texts.append(text.trimmingCharacters(in: .whitespacesAndNewlines))
                phrasesWithoutText = max(0, phrasesWithoutText - 1)
            case .speechEnded(let seconds): isAtEnd = seconds >= Double(pcm.count) / Double(Self.bytesPerSecond) - 0.1
            case .failed(let message): throw LLMKitError.networkError(message)
            case .interim, .endingSoon: break
            }
            if isAtEnd, phrasesWithoutText == 0, !texts.isEmpty { return Self.joined(texts) }
        }
        throw LLMKitError.networkError("The last seconds got no text.")
    }

    private func transcribeFile(_ pcm: Data) async throws -> String {
        try await GeminiTranscriptionClient.transcribe(
            audioData: Self.wav(pcm), apiKey: apiKey, model: batchModel, language: language,
            customVocabulary: vocabulary, timeout: 60)
    }

    /// Same request as `GeminiTranscriptionClient`, with the audio inside it. Uploading a file first and deleting it
    /// afterwards took 3 of the 5 seconds.
    private func transcribeInline(_ pcm: Data) async throws -> String {
        let isAuto = language?.isEmpty != false || language?.lowercased() == "auto"
        let body: [String: Any] = [
            "model": batchModel,
            "input": [["type": "audio", "data": Self.wav(pcm).base64EncodedString(), "mime_type": "audio/wav"]],
            "store": false,
            "generation_config": [
                "transcription_config": [
                    "language_codes": isAuto ? [] : [language ?? ""],
                    "custom_vocabulary": GeminiLiveConnection.terms(vocabulary),
                    "mode": ["type": "verbatim"],
                ] as [String: Any]
            ],
        ]
        var request = URLRequest(url: URL(string: "https://generativelanguage.googleapis.com/v1beta/interactions")!)
        request.httpMethod = "POST"
        request.timeoutInterval = 30
        request.setValue(apiKey, forHTTPHeaderField: "x-goog-api-key")
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: body)

        let (data, response) = try await URLSession.shared.data(for: request)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard (200..<300).contains(status) else {
            throw LLMKitError.httpError(statusCode: status, message: String(decoding: data, as: UTF8.self))
        }
        let steps = (try JSONSerialization.jsonObject(with: data) as? [String: Any])?["steps"] as? [[String: Any]] ?? []
        let text = steps.filter { $0["type"] as? String == "model_output" }
            .flatMap { $0["content"] as? [[String: Any]] ?? [] }
            .filter { $0["type"] as? String == "text" }
            .compactMap { $0["text"] as? String }
            .joined()
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !text.isEmpty else { throw LLMKitError.noResultReturned }
        return text
    }

    private func received(_ event: GeminiLiveConnection.Event, from connectionID: UUID) {
        guard !ended, let part = parts.last(where: { $0.connectionID == connectionID }), !part.isLost else { return }
        part.lastEventAt = .now
        #if LIVE_TEST
            var event = event
            if case .final(let text) = event {
                finalCount += 1
                if finalCount == mergedFinal { heldText = text; log("TEST holds final \(finalCount)"); return }
                if let held = heldText { event = .final(held + " " + text); heldText = nil }
            }
            switch event {
            case .final(let text): log("final \(text.split(separator: " ").count) words, sent \(part.sent / Self.bytesPerSecond) s: \(text.debugDescription.suffix(90)) | preview was: \(part.interim.debugDescription.suffix(90)) | waiting \(part.phrasesWithoutText) texts \(part.pendingTexts.count) ends \(part.pendingEnds.count)")
            case .speechStarted: log("speech started")
            case .speechEnded(let seconds): log("speech ended at \(Double(part.start) / 32_000 + seconds) s")
            default: break
            }
        #endif
        switch event {
        case .interim, .final, .speechStarted: part.heardSpeech = true
        default: break
        }
        switch event {
        case .interim(let text):
            part.interim = text
            publish()
        case .final(let text):
            part.pendingTexts.append(text.trimmingCharacters(in: .whitespacesAndNewlines))
            part.phrasesWithoutText = max(0, part.phrasesWithoutText - 1)
            part.interim = ""
            part.confirmFinishedPhrases()
            publish()
        case .speechStarted:
            part.phrasesWithoutText += 1
        case .speechEnded(let seconds):
            part.pendingEnds.append(part.start + Int(seconds * 16_000) * 2)
            part.confirmFinishedPhrases()
        case .endingSoon:
            part.limitReached = true
        case .failed(let message):
            lost(part, message)
        }
    }

    private func publish() {
        let text = Self.joined(parts.map(\.liveText))
        if !text.isEmpty { events.yield(.partial(text: text)) }
    }

    /// A dead network gives no error for a long time, but it does not answer a ping either.
    private func startPinging() {
        pinging = Task {
            while !Task.isCancelled, !ended {
                try? await Task.sleep(for: .seconds(Self.pingInterval))
                guard !Task.isCancelled, let part = parts.last, part.end == nil, !part.isLost,
                    let connection = part.connection
                else { continue }
                if await !connection.isAlive(), part.end == nil { lost(part, "no answer to a ping") }
            }
        }
    }

    // MARK: - Sound

    private func measureLevels() {
        let window = Self.bytesPerSecond / 10
        while (levels.count + 1) * window <= audio.count {
            let offset = levels.count * window
            let sum = audio.withUnsafeBytes { raw in
                stride(from: offset, to: offset + window, by: 2).reduce(0.0) {
                    let sample = Double(Int16(littleEndian: raw.loadUnaligned(fromByteOffset: $1, as: Int16.self)))
                    return $0 + sample * sample
                }
            }
            levels.append((sum / Double(window / 2)).squareRoot())
        }
    }

    private func shouldMoveOn(from part: Part) -> Bool {
        guard part.end == nil, !part.isLost, part.connection != nil else { return false }
        let open = max((ContinuousClock.now - part.openedAt) / .seconds(1),
                       Double(audio.count - part.start) / Double(Self.bytesPerSecond))
        guard open >= moveOnAfter || part.limitReached else { return false }
        if open >= moveOnAfter + Self.forceMoveOnAfter { return true }
        // Quiet compared with the last half minute of this speaker and room.
        let recent = levels.suffix(300).sorted()
        guard recent.count >= 50 else { return false }
        let quiet = recent[recent.count / 10] * 1.2
        // A clear pause first. If none comes, a short one is better than a cut in the middle of a word.
        let pause = open < moveOnAfter + 40 ? 7 : 4
        return levels.suffix(pause).allSatisfy { $0 <= quiet }
    }

    private func loudSeconds(from start: Int, to end: Int, above level: Double) -> Double {
        let window = Self.bytesPerSecond / 10
        let first = min(start / window, levels.count)
        let last = max(first, min(levels.count, (end + window - 1) / window))
        return Double(levels[first..<last].filter { $0 > level }.count) / 10
    }

    /// The middle of the quietest 0.4 s.
    private func quietestOffset(from start: Int, to end: Int) -> Int {
        let window = Self.bytesPerSecond / 10
        let first = start / window + 1
        let last = min(levels.count, end / window) - 3
        guard last > first else { return end - end % 2 }
        let best = (first..<last).min { levels[$0..<$0 + 4].max()! < levels[$1..<$1 + 4].max()! }!
        return (best + 2) * window
    }

    private static func joined(_ texts: [String]) -> String {
        texts.filter { !$0.isEmpty }.joined(separator: " ")
    }

    /// `text` without the beginning that `earlier` already ends with. Two transcriptions of the same speech differ
    /// in a few words, so this looks for the best alignment, not for equal text.
    static func withoutRepeat(of earlier: String, in text: String) -> String {
        let words = text.split(whereSeparator: \.isWhitespace)
        let new = words.prefix(400).map(key)  // About three minutes of speech, more would be slow to compare.
        let old = earlier.split(whereSeparator: \.isWhitespace).suffix(new.count + 100).map(key)
        guard !new.isEmpty, !old.isEmpty else { return text }

        // scores[j]: the best match of the last words of `old` with the first j words of `new`.
        var scores = (0...new.count).map { -$0 }
        for word in old {
            var next = [0]
            for j in 1...new.count {
                next.append(max(scores[j - 1] + (isSame(word, new[j - 1]) ? 1 : -1), scores[j] - 1, next[j - 1] - 1))
            }
            scores = next
        }
        let best = scores.indices.max { scores[$0] < scores[$1] }!
        guard scores[best] >= min(3, new.count), scores[best] * 2 >= best else { return text }
        return words[best...].joined(separator: " ")
    }

    private static func key(_ word: Substring) -> String { String(word.lowercased().filter { $0.isLetter || $0.isNumber }) }

    private static func isSame(_ a: String, _ b: String) -> Bool {
        a == b || a.commonPrefix(with: b).count * 5 >= max(a.count, b.count, 5) * 3
    }

    /// `draft` up to where `end` begins, then `end`. Nil when the end of `draft` is not found in `end`:
    /// then words between them may be missing.
    static func glued(_ draft: String, _ end: String) -> String? {
        let draftWords = draft.split(whereSeparator: \.isWhitespace), new = end.split(whereSeparator: \.isWhitespace)
        let skipped = max(0, draftWords.count - new.count * 2 - 10)
        let a = draftWords[skipped...].map(key), b = new.map(key)
        guard !a.isEmpty, !b.isEmpty else { return nil }

        // scores[i][j]: the best match of the last words before i in `a` with exactly the first j words of `b`.
        var scores = [(0...b.count).map { -$0 }]
        for i in 1...a.count {
            var row = [0]
            for j in 1...b.count {
                row.append(max(scores[i - 1][j - 1] + (isSame(a[i - 1], b[j - 1]) ? 1 : -1), scores[i - 1][j] - 1, row[j - 1] - 1))
            }
            scores.append(row)
        }
        var i = a.count, j = (0...b.count).max { scores[i][$0] < scores[i][$1] }!
        let overlap = j
        var same: [(Int, Int)] = []
        while i > 0, j > 0 {
            let isMatch = isSame(a[i - 1], b[j - 1])
            if scores[i][j] == scores[i - 1][j - 1] + (isMatch ? 1 : -1) {
                i -= 1
                j -= 1
                if isMatch { same.append((i, j)) }
            } else if scores[i][j] == scores[i - 1][j] - 1 {
                i -= 1
            } else {
                j -= 1
            }
        }
        same.reverse()
        guard same.count >= 3, same.count * 5 >= overlap * 3 else { return nil }
        // The first word of `end` can be cut in half, so the texts meet at the first two equal words in a row.
        let meeting = zip(same, same.dropFirst()).first { $0.0 + 1 == $1.0 && $0.1 + 1 == $1.1 }?.0 ?? same[0]
        return (draftWords[..<(skipped + meeting.0)] + new[meeting.1...]).joined(separator: " ")
    }

    private static func wav(_ pcm: Data) -> Data {
        func bytes<T: FixedWidthInteger>(_ value: T) -> Data { withUnsafeBytes(of: value.littleEndian) { Data($0) } }
        var data = Data("RIFF".utf8) + bytes(UInt32(36 + pcm.count)) + Data("WAVEfmt ".utf8)
        data += bytes(UInt32(16)) + bytes(UInt16(1)) + bytes(UInt16(1)) + bytes(UInt32(16_000))
        data += bytes(UInt32(bytesPerSecond)) + bytes(UInt16(2)) + bytes(UInt16(16))
        return data + Data("data".utf8) + bytes(UInt32(pcm.count)) + pcm
    }
}

/// One Gemini live transcription session of up to 10 minutes.
/// Docs: https://aistudio.google.com/docs/live-api/live-transcribe
actor GeminiLiveConnection {
    enum Event: Sendable {
        case interim(String)
        case final(String)
        case speechStarted
        /// Everything up to this second of the session has its final text.
        case speechEnded(seconds: Double)
        case endingSoon
        case failed(String)
    }

    private static let endpoint =
        "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
    private static let liveModels = [
        "gemini-transcribe-1": "gemini-transcribe-live-1",
        "gemini-3.5-transcribe": "gemini-3.5-transcribe-live",
    ]
    private static let handshakeTimeout: Double = 6

    private let onEvent: @Sendable (Event) async -> Void
    private var session: URLSession?
    private var socket: URLSessionWebSocketTask?
    private var receiver: Task<Void, Never>?

    init(onEvent: @escaping @Sendable (Event) async -> Void) {
        self.onEvent = onEvent
    }

    static func setupMessage(batchModel: String, language: String?, vocabulary: [String]) throws -> String {
        guard let model = liveModels[batchModel] else { throw LLMKitError.unsupportedModel(batchModel) }
        let isAuto = language?.isEmpty != false || language?.lowercased() == "auto"
        return try message([
            "setup": [
                "model": "models/\(model)",
                "generationConfig": ["responseModalities": ["TEXT"]],
                "inputAudioTranscription": [
                    "languageCodes": isAuto ? [] : [language ?? ""],
                    "customVocabulary": terms(vocabulary),
                    "mode": "VERBATIM",
                ] as [String: Any],
            ] as [String: Any]
        ])
    }

    static func terms(_ vocabulary: [String]) -> [String] {
        var seen = Set<String>()
        return Array(
            vocabulary
                .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                .filter { !$0.isEmpty && seen.insert($0.lowercased()).inserted }
                .prefix(GeminiTranscriptionClient.maxVocabularyTerms))
    }

    func connect(apiKey: String, setup: String) async throws {
        var components = URLComponents(string: Self.endpoint)!
        components.queryItems = [URLQueryItem(name: "key", value: apiKey)]
        let session = URLSession(configuration: .ephemeral)
        let socket = session.webSocketTask(with: components.url!)
        self.session = session
        self.socket = socket
        socket.resume()

        // Closing the socket ends a handshake that hangs.
        let timer = Task {
            try await Task.sleep(for: .seconds(Self.handshakeTimeout))
            socket.cancel(with: .goingAway, reason: nil)
        }
        defer { timer.cancel() }
        do {
            try await socket.send(.string(setup))
            while true {
                let json = Self.object(from: try await socket.receive())
                if json["setupComplete"] != nil { break }
                if let error = json["error"] as? [String: Any] {
                    throw LLMKitError.networkError(error["message"] as? String ?? "Gemini refused the session.")
                }
            }
        } catch {
            let reason = socket.closeReason.flatMap { String(data: $0, encoding: .utf8) }
            close()
            throw reason.map { LLMKitError.networkError($0) } ?? error
        }

        receiver = Task { [weak self, onEvent] in
            do {
                while !Task.isCancelled {
                    for event in Self.events(from: Self.object(from: try await socket.receive())) { await onEvent(event) }
                }
            } catch {
                guard !Task.isCancelled, self != nil else { return }
                let reason = socket.closeReason.flatMap { String(data: $0, encoding: .utf8) } ?? error.localizedDescription
                await onEvent(.failed("code \(socket.closeCode.rawValue) \(reason)"))
            }
        }
    }

    func send(_ pcm: Data) async throws {
        try await send(["audio": ["data": pcm.base64EncodedString(), "mimeType": "audio/pcm;rate=16000"]])
    }

    func endAudio() async throws { try await send(["audioStreamEnd": true]) }

    func isAlive() async -> Bool {
        guard let socket else { return false }
        let (answers, continuation) = AsyncStream<Bool>.makeStream()
        socket.sendPing { error in continuation.yield(error == nil) }
        let timer = Task {
            try await Task.sleep(for: .seconds(6))
            continuation.yield(false)
        }
        defer { timer.cancel() }
        for await answer in answers { return answer }
        return true
    }

    #if LIVE_TEST
        /// Breaks the socket the way a lost network does: the receiver gets an error.
        func kill() { socket?.cancel(with: .abnormalClosure, reason: nil) }
    #endif

    func close() {
        receiver?.cancel()
        receiver = nil
        socket?.cancel(with: .normalClosure, reason: nil)
        socket = nil
        session?.invalidateAndCancel()
        session = nil
    }

    // MARK: - Messages

    private func send(_ input: [String: Any]) async throws {
        guard let socket else { throw LLMKitError.networkError("Not connected to Gemini.") }
        try await socket.send(.string(try Self.message(["realtimeInput": input])))
    }

    private static func message(_ object: [String: Any]) throws -> String {
        String(decoding: try JSONSerialization.data(withJSONObject: object), as: UTF8.self)
    }

    private static func object(from message: URLSessionWebSocketTask.Message) -> [String: Any] {
        let data: Data
        switch message {
        case .string(let text): data = Data(text.utf8)
        case .data(let bytes): data = bytes
        @unknown default: return [:]
        }
        return (try? JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
    }

    static func events(from json: [String: Any]) -> [Event] {
        var events: [Event] = []
        let content = json["serverContent"] as? [String: Any]
        if let interim = (content?["interimInputTranscription"] as? [String: Any])?["text"] as? String,
            !interim.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        {
            events.append(.interim(interim))
        }
        if let final = content?["inputTranscription"] as? [String: Any] {
            events.append(.final(final["text"] as? String ?? ""))
        }
        if let activity = json["voiceActivity"] as? [String: Any] {
            switch activity["type"] as? String {
            case "ACTIVITY_START":
                events.append(.speechStarted)
            case "ACTIVITY_END":
                let offset = (activity["audioOffset"] as? String ?? "").replacingOccurrences(of: "s", with: "")
                if let seconds = Double(offset) { events.append(.speechEnded(seconds: seconds)) }
            default:
                break
            }
        }
        if json["goAway"] != nil { events.append(.endingSoon) }
        if let error = json["error"] as? [String: Any] {
            events.append(.failed(error["message"] as? String ?? "Gemini reported an error."))
        }
        return events
    }
}
