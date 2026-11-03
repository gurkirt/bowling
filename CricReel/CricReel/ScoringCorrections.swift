//
//  ScoringCorrections.swift
//  CricReel
//
//  Between-ball events and corrections: retire a batter (hurt / out), correct a wrongly
//  entered batter, and edit any past ball — runs, extras, who's out / not out, who was on
//  strike, bowler of the over — or add a missed ball / delete one. Every edit re-flows the
//  rest of the innings (over numbers, strike, scores, commentary).
//

import SwiftUI
import SwiftData

// MARK: - Retire a batter

/// What `RetireBatterSheet` decided; turned into a non-bowled `Delivery` by ScoringView.
struct RetirementInput {
    var batterID: UUID
    var kind: DismissalType          // .retiredHurt or .retiredOut
    var replacementID: UUID?
    var strikerAfterID: UUID?
    var nonStrikerAfterID: UUID?
}

struct RetireBatterSheet: View {
    let strikerID: UUID
    let nonStrikerID: UUID?          // nil when batting alone (last man stands)
    let availableBatters: [UUID]
    let lastManStands: Bool
    let lookup: PlayerLookup
    var onCommit: (RetirementInput) -> Void

    @Environment(\.dismiss) private var dismiss
    @State private var retiringIsStriker = true
    @State private var kind: DismissalType = .retiredHurt
    @State private var replacementID: UUID?
    @State private var newBatterOnStrike = true

    private var retiringID: UUID { retiringIsStriker ? strikerID : (nonStrikerID ?? strikerID) }
    private var remainingID: UUID? { retiringIsStriker ? nonStrikerID : strikerID }
    private var candidates: [UUID] { availableBatters.filter { $0 != retiringID } }
    /// Nobody can come in and the other batter can't carry on alone.
    private var blocked: Bool {
        kind == .retiredHurt && candidates.isEmpty && !(lastManStands && remainingID != nil)
    }

    var body: some View {
        NavigationStack {
            Form {
                if let ns = nonStrikerID {
                    Section("Batter") {
                        Picker("Batter", selection: $retiringIsStriker) {
                            Text(lookup.name(strikerID)).tag(true)
                            Text(lookup.name(ns)).tag(false)
                        }
                        .pickerStyle(.segmented)
                    }
                }
                Section {
                    Picker("Type", selection: $kind) {
                        Text("Retired hurt").tag(DismissalType.retiredHurt)
                        Text("Retired out").tag(DismissalType.retiredOut)
                    }
                    .pickerStyle(.segmented)
                } footer: {
                    Text(kind == .retiredHurt
                         ? "Not out — they can come back in later when a wicket falls."
                         : "Counts as a wicket (not credited to the bowler).")
                }
                Section("Coming in") {
                    if candidates.isEmpty {
                        if lastManStands, let r = remainingID {
                            Text("Last man stands — \(lookup.name(r)) bats on alone.").foregroundStyle(.secondary)
                        } else if kind == .retiredOut {
                            Text("No batter left — the innings ends.").foregroundStyle(.secondary)
                        } else {
                            Text("Nobody left to come in. Record it as retired out to close the innings.")
                                .foregroundStyle(.orange)
                        }
                    } else {
                        Picker("New batter", selection: $replacementID) {
                            ForEach(candidates, id: \.self) { Text(lookup.name($0)).tag(UUID?.some($0)) }
                        }
                        if remainingID != nil {
                            Toggle("New batter on strike", isOn: $newBatterOnStrike)
                        }
                    }
                }
            }
            .navigationTitle("Retire Batter")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
                ToolbarItem(placement: .confirmationAction) { Button("Save") { save() }.disabled(blocked) }
            }
            .onAppear { replacementID = candidates.first }
            .onChange(of: retiringIsStriker) { _, isStriker in
                newBatterOnStrike = isStriker
                if let r = replacementID, !candidates.contains(r) { replacementID = candidates.first }
            }
        }
    }

    private func save() {
        var input = RetirementInput(batterID: retiringID, kind: kind)
        let incoming = candidates.isEmpty ? nil : replacementID
        input.replacementID = incoming
        switch (incoming, remainingID) {
        case let (inc?, rem?):
            input.strikerAfterID = newBatterOnStrike ? inc : rem
            input.nonStrikerAfterID = newBatterOnStrike ? rem : inc
        case let (inc?, nil):
            input.strikerAfterID = inc                         // was batting alone
        case let (nil, rem?) where lastManStands:
            input.strikerAfterID = rem                         // survivor bats alone
        default:
            break                                              // innings over
        }
        onCommit(input)
        dismiss()
    }
}

// MARK: - Correct a wrongly entered batter

struct CorrectBatterSheet: View {
    let strikerID: UUID
    let nonStrikerID: UUID?
    /// Lineup players who haven't appeared in this innings.
    let candidates: [UUID]
    let lookup: PlayerLookup
    var onCommit: (_ wrong: UUID, _ right: UUID) -> Void

    @Environment(\.dismiss) private var dismiss
    @State private var wrongIsStriker = true
    @State private var rightID: UUID?

    var body: some View {
        NavigationStack {
            Form {
                Section("Entered by mistake") {
                    if let ns = nonStrikerID {
                        Picker("Batter", selection: $wrongIsStriker) {
                            Text(lookup.name(strikerID)).tag(true)
                            Text(lookup.name(ns)).tag(false)
                        }
                        .pickerStyle(.segmented)
                    } else {
                        Text(lookup.name(strikerID))
                    }
                }
                Section {
                    if candidates.isEmpty {
                        Text("Every player in the lineup has already batted.").foregroundStyle(.secondary)
                    } else {
                        Picker("Actually batting", selection: $rightID) {
                            ForEach(candidates, id: \.self) { Text(lookup.name($0)).tag(UUID?.some($0)) }
                        }
                    }
                } footer: {
                    Text("Every ball this innings is updated as if the right player had been entered — runs, balls faced and dismissals move to them.")
                }
            }
            .navigationTitle("Correct Batter")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Save") {
                        if let r = rightID {
                            onCommit(wrongIsStriker ? strikerID : (nonStrikerID ?? strikerID), r)
                        }
                        dismiss()
                    }
                    .disabled(rightID == nil)
                }
            }
            .onAppear { rightID = candidates.first }
        }
    }
}

// MARK: - Ball corrections

/// Edits to past balls that keep the rest of the innings consistent. Wickets record
/// absolute post-ball batters, so a change to who's out (or whether anyone is) also swaps
/// those batters in every later ball; then `finish` re-numbers and re-derives strike.
enum BallCorrections {

    /// Replace batter IDs per `map` in every ball after `ball`.
    static func remap(_ map: [UUID: UUID], in innings: Innings, after ball: Delivery) {
        func f(_ id: UUID) -> UUID { map[id] ?? id }
        func f(_ id: UUID?) -> UUID? { id.map { map[$0] ?? $0 } }
        for d in innings.deliveries where d.sequence > ball.sequence {
            d.strikerID = f(d.strikerID)
            d.nonStrikerID = f(d.nonStrikerID)
            d.strikerAfterID = f(d.strikerAfterID)
            d.nonStrikerAfterID = f(d.nonStrikerAfterID)
            d.newBatterID = f(d.newBatterID)
            d.dismissedPlayerID = f(d.dismissedPlayerID)
        }
    }

    /// Wrong batter given out (e.g. a run-out at the other end): `newOut` was out instead,
    /// so the two batters trade places from this ball on.
    static func changeBatterOut(_ ball: Delivery, to newOut: UUID, in innings: Innings) {
        let old = ball.dismissedPlayerID ?? ball.strikerID
        guard ball.isWicket, old != newOut else { return }
        let swap = [old: newOut, newOut: old]
        ball.dismissedPlayerID = newOut
        ball.strikerAfterID = ball.strikerAfterID.map { swap[$0] ?? $0 }
        ball.nonStrikerAfterID = ball.nonStrikerAfterID.map { swap[$0] ?? $0 }
        remap(swap, in: innings, after: ball)
    }

    /// Not out after all: the batter who came in never did, so their later balls go back
    /// to the batter who stayed. Strike after this ball follows the runs again.
    static func removeWicket(_ ball: Delivery, in innings: Innings) {
        guard ball.isWicket else { return }
        let out = ball.dismissedPlayerID ?? ball.strikerID
        let incoming = ball.newBatterID
        ball.isWicket = false
        ball.dismissalType = nil
        ball.dismissedPlayerID = nil
        ball.fielderID = nil
        ball.newBatterID = nil
        ball.strikerAfterID = nil
        ball.nonStrikerAfterID = nil
        if let incoming { remap([incoming: out], in: innings, after: ball) }
    }

    /// Wrong batter on strike for `ball`: pin the batters after the previous ball (or the
    /// openers, for the first ball); later strike follows from there.
    static func setStriker(_ striker: UUID, for ball: Delivery, in innings: Innings) {
        guard striker != ball.strikerID, ball.nonStrikerID != ball.strikerID else { return }
        let other = striker == ball.nonStrikerID ? ball.strikerID : ball.nonStrikerID
        if let prev = innings.orderedDeliveries.last(where: { $0.sequence < ball.sequence }) {
            prev.strikerAfterID = striker
            prev.nonStrikerAfterID = other
        } else {
            innings.openerStrikerID = striker
            innings.openerNonStrikerID = other
        }
    }

    /// Runs / extras for a ball, resolved with the match's rules.
    static func applyRuns(extra: ExtraType, runs: Int, to d: Delivery, rules: InningsRules) {
        let r = ScoringEngine.resolve(extra: extra, padRuns: runs, rules: rules)
        d.extraType = extra
        d.runsOffBat = r.runsOffBat
        d.extraRuns = r.extraRuns
        d.physicalRuns = r.physicalRuns
        d.bowlerChargedRuns = r.bowlerChargedRuns
        d.isLegalDelivery = r.isLegal
        d.facedByBatsman = r.faced
        var input = BallInput()
        input.extra = extra
        input.padRuns = runs
        input.isWicket = d.isWicket
        d.highlightTags = ScoringEngine.highlightTags(for: input)
    }

    /// A ball the scorer missed, added before or after `anchor` (same bowler; who faced it
    /// comes from the replay). No clip.
    @discardableResult
    static func insertBall(near anchor: Delivery, before: Bool, extra: ExtraType, runs: Int,
                           in innings: Innings, match: Match, context: ModelContext) -> Delivery {
        let at = before ? anchor.sequence : anchor.sequence + 1
        for d in innings.deliveries where d.sequence >= at { d.sequence += 1 }
        let ball = Delivery(sequence: at, overNumber: anchor.overNumber, ballInOver: anchor.ballInOver,
                            strikerID: anchor.strikerID, nonStrikerID: anchor.nonStrikerID,
                            bowlerID: anchor.bowlerID)
        applyRuns(extra: extra, runs: runs, to: ball, rules: MatchScoring.rules(for: match, innings: innings))
        context.insert(ball)
        innings.deliveries.append(ball)
        return ball
    }

    /// A ball that didn't happen (double entry). Wickets can't be deleted — mark them not
    /// out first. The clip file, if any, is kept.
    static func deleteBall(_ ball: Delivery, in innings: Innings, context: ModelContext) {
        guard !ball.isWicket, ball.newBatterID == nil else { return }
        innings.deliveries.removeAll { $0.id == ball.id }
        context.delete(ball)
    }

    /// Re-number (sequences stay 0…n-1 so live scoring appends after them), re-flow over
    /// numbers and strike, and rewrite commentary.
    static func finish(_ innings: Innings, match: Match, lookup: PlayerLookup) {
        for (i, d) in innings.orderedDeliveries.enumerated() { d.sequence = i }
        MatchScoring.reflow(innings, in: match)
        MatchScoring.refreshCommentary(innings, lookup: lookup)
    }
}

// MARK: - Edit a past ball

struct EditBallSheet: View {
    @Bindable var delivery: Delivery
    let match: Match
    let lookup: PlayerLookup

    @Environment(\.dismiss) private var dismiss
    @Environment(\.modelContext) private var context
    @State private var extra: ExtraType = .none
    @State private var runs = 0
    @State private var dismissal: DismissalType = .bowled
    @State private var batterOut: UUID?
    @State private var notOut = false
    @State private var fielderID: UUID?
    @State private var bowlerID: UUID?
    @State private var striker: UUID?
    @State private var inserting: InsertRequest?
    @State private var confirmingDelete = false

    private struct InsertRequest: Identifiable {
        let before: Bool
        var id: Bool { before }
    }

    private var innings: Innings? { delivery.innings }
    private var bowlingSide: [UUID] {
        innings.map { MatchScoring.bowlingOrder(for: $0, in: match) } ?? []
    }
    private var isWicket: Bool { delivery.isWicket && !notOut }
    /// Both batters at the crease for this ball (one when batting alone).
    private var batters: [UUID] {
        delivery.nonStrikerID == delivery.strikerID ? [delivery.strikerID] : [delivery.strikerID, delivery.nonStrikerID]
    }
    private var changesLegality: Bool {
        guard let innings else { return false }
        let rules = MatchScoring.rules(for: match, innings: innings)
        return ScoringEngine.resolve(extra: extra, padRuns: runs, rules: rules).isLegal != delivery.isLegalDelivery
    }
    private var originalOut: UUID { delivery.dismissedPlayerID ?? delivery.strikerID }

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    LabeledContent("Ball", value: "\(delivery.overNumber).\(delivery.ballInOver)")
                    LabeledContent("Recorded", value: DeliveryFormatting.outcome(delivery))
                }

                if batters.count == 2 && !delivery.isRetirement {
                    Section {
                        Picker("On strike", selection: $striker) {
                            ForEach(batters, id: \.self) { Text(lookup.name($0)).tag(UUID?.some($0)) }
                        }
                        .pickerStyle(.segmented)
                    } header: {
                        Text("On strike")
                    } footer: {
                        if striker != delivery.strikerID {
                            Text("\(lookup.name(striker)) faced this ball; strike for the following balls is worked out again from here.")
                                .foregroundStyle(.orange)
                        }
                    }
                }

                if isWicket {
                    wicketSections
                } else {
                    runsSection
                }

                if !delivery.isRetirement {
                    Section {
                        Picker("Bowler", selection: $bowlerID) {
                            ForEach(bowlingSide, id: \.self) { Text(lookup.name($0)).tag(UUID?.some($0)) }
                        }
                    } header: {
                        Text("Bowler")
                    } footer: {
                        Text("Changes the bowler for the whole of over \(delivery.overNumber + 1).")
                    }

                    Section {
                        Button { inserting = InsertRequest(before: true) } label: {
                            Label("Add missed ball before this", systemImage: "arrow.up.to.line")
                        }
                        Button { inserting = InsertRequest(before: false) } label: {
                            Label("Add missed ball after this", systemImage: "arrow.down.to.line")
                        }
                        Button(role: .destructive) { confirmingDelete = true } label: {
                            Label("Delete this ball", systemImage: "trash")
                        }
                        .disabled(delivery.isWicket)
                    } header: {
                        Text("Missed or extra ball")
                    } footer: {
                        Text(delivery.isWicket
                             ? "To delete a wicket ball, mark it not out first."
                             : "Overs, strike and scores for the rest of the innings are recalculated.")
                    }
                }
            }
            .navigationTitle("Edit Ball")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
                ToolbarItem(placement: .confirmationAction) { Button("Save") { save(); dismiss() } }
            }
            .onAppear(perform: load)
            .sheet(item: $inserting) { req in
                InsertBallSheet(before: req.before, anchor: delivery, lookup: lookup) { extra, runs in
                    insert(before: req.before, extra: extra, runs: runs)
                }
            }
            .confirmationDialog("Delete this ball?", isPresented: $confirmingDelete, titleVisibility: .visible) {
                Button("Delete Ball", role: .destructive) { deleteBall() }
            } message: {
                Text("\(DeliveryFormatting.outcome(delivery)) at \(delivery.overNumber).\(delivery.ballInOver) is removed and the rest of the innings recalculated. Its clip stays in the app's files.")
            }
        }
    }

    // MARK: Sections

    @ViewBuilder
    private var wicketSections: some View {
        Section("Dismissal") {
            Picker("How out", selection: $dismissal) {
                ForEach(DismissalType.valid(on: delivery.extraType)) { Text($0.displayName).tag($0) }
            }
            if dismissal.involvesFielder {
                Picker(dismissal == .runOut ? "Run out by" : "Fielder", selection: $fielderID) {
                    Text("—").tag(UUID?.none)
                    ForEach(bowlingSide, id: \.self) { Text(lookup.name($0)).tag(UUID?.some($0)) }
                }
            }
            if dismissal == .runOut && delivery.extraType == .none {
                Stepper("Runs completed: \(runs)", value: $runs, in: 0...6)
            }
        }
        if dismissal.asksStrike && batters.count == 2 {
            Section {
                Picker("Batter out", selection: $batterOut) {
                    ForEach(batters, id: \.self) { Text(lookup.name($0)).tag(UUID?.some($0)) }
                }
                .pickerStyle(.segmented)
            } header: {
                Text("Batter out")
            } footer: {
                if let b = batterOut, b != originalOut {
                    Text("\(lookup.name(b)) was out, not \(lookup.name(originalOut)): from this ball on, the two swap in the record.")
                        .foregroundStyle(.orange)
                }
            }
        }
        Section {
            Button(role: .destructive) { withAnimation { notOut = true; runs = 0; extra = delivery.extraType } } label: {
                Label("Not out — remove wicket", systemImage: "arrow.uturn.backward")
            }
        } footer: {
            if let n = delivery.newBatterID {
                Text("\(lookup.name(n))'s later balls go back to \(lookup.name(originalOut)).")
            }
        }
    }

    private var runsSection: some View {
        Section {
            LabeledContent("Change to") {
                Text(previewOutcome).font(.headline)
            }
            ScoringPad(onScore: { e, r in extra = e; runs = r },
                       onWicket: { _, _ in },
                       showsWickets: false)
                .listRowInsets(EdgeInsets(top: 8, leading: 8, bottom: 8, trailing: 8))
        } header: {
            Text(notOut ? "Not out — runs and extras" : "Runs and extras")
        } footer: {
            if notOut, let n = delivery.newBatterID {
                Text("Wicket removed on save; \(lookup.name(n))'s later balls go back to \(lookup.name(originalOut)).")
                    .foregroundStyle(.orange)
            } else if changesLegality {
                Text("This changes whether the ball counts in the over, so later balls move between overs.")
                    .foregroundStyle(.orange)
            }
        }
    }

    private var previewOutcome: String {
        switch extra {
        case .none:   return runs == 0 ? "No run" : "\(runs) run\(runs == 1 ? "" : "s")"
        case .wide:   return "Wide" + (runs > 0 ? " +\(runs)" : "")
        case .noBall: return "No Ball" + (runs > 0 ? ", \(runs)" : "")
        case .bye:    return "\(runs) Bye\(runs == 1 ? "" : "s")"
        case .legBye: return "\(runs) Leg Bye\(runs == 1 ? "" : "s")"
        }
    }

    // MARK: Actions

    private func load() {
        let input = MatchScoring.ballInput(from: delivery)
        extra = input.extra
        runs = input.padRuns
        dismissal = delivery.dismissalType ?? .bowled
        batterOut = originalOut
        fielderID = delivery.fielderID
        bowlerID = delivery.bowlerID
        striker = delivery.strikerID
    }

    private func save() {
        guard let innings else { return }
        let rules = MatchScoring.rules(for: match, innings: innings)
        if let s = striker { BallCorrections.setStriker(s, for: delivery, in: innings) }

        if delivery.isWicket && notOut {
            BallCorrections.removeWicket(delivery, in: innings)
            BallCorrections.applyRuns(extra: extra, runs: runs, to: delivery, rules: rules)
        } else if delivery.isWicket {
            delivery.dismissalType = dismissal
            delivery.fielderID = dismissal.involvesFielder ? fielderID : nil
            // Only run-outs (and "other") can be the non-striker.
            let out = dismissal.asksStrike ? (batterOut ?? originalOut) : delivery.strikerID
            BallCorrections.changeBatterOut(delivery, to: out, in: innings)
            // Only a run-out on a fair ball carries runs completed.
            if delivery.extraType == .none {
                BallCorrections.applyRuns(extra: .none, runs: dismissal == .runOut ? runs : 0,
                                          to: delivery, rules: rules)
            }
        } else if !delivery.isRetirement {
            BallCorrections.applyRuns(extra: extra, runs: runs, to: delivery, rules: rules)
        }

        if let newBowler = bowlerID, newBowler != delivery.bowlerID {
            let old = delivery.bowlerID, over = delivery.overNumber
            for d in innings.deliveries where d.overNumber == over && d.bowlerID == old {
                d.bowlerID = newBowler
            }
        }
        BallCorrections.finish(innings, match: match, lookup: lookup)
    }

    private func insert(before: Bool, extra: ExtraType, runs: Int) {
        guard let innings else { return }
        BallCorrections.insertBall(near: delivery, before: before, extra: extra, runs: runs,
                                   in: innings, match: match, context: context)
        BallCorrections.finish(innings, match: match, lookup: lookup)
        dismiss()
    }

    private func deleteBall() {
        guard let innings else { return }
        BallCorrections.deleteBall(delivery, in: innings, context: context)
        BallCorrections.finish(innings, match: match, lookup: lookup)
        dismiss()
    }
}

// MARK: - Add a missed ball

struct InsertBallSheet: View {
    let before: Bool
    let anchor: Delivery
    let lookup: PlayerLookup
    var onSave: (ExtraType, Int) -> Void

    @Environment(\.dismiss) private var dismiss
    @State private var extra: ExtraType = .none
    @State private var runs = 0
    @State private var chosen = false

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    LabeledContent("Bowler", value: lookup.name(anchor.bowlerID))
                    LabeledContent("Missed ball", value: chosen ? outcome : "Tap the result below")
                } footer: {
                    Text("Added \(before ? "before" : "after") \(anchor.overNumber).\(anchor.ballInOver). Who faced it, and the strike and overs after it, are worked out from the record.")
                }
                Section("Result") {
                    ScoringPad(onScore: { e, r in extra = e; runs = r; chosen = true },
                               onWicket: { _, _ in },
                               showsWickets: false)
                        .listRowInsets(EdgeInsets(top: 8, leading: 8, bottom: 8, trailing: 8))
                }
            }
            .navigationTitle("Add Missed Ball")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .cancellationAction) { Button("Cancel") { dismiss() } }
                ToolbarItem(placement: .confirmationAction) {
                    Button("Add") { onSave(extra, runs); dismiss() }.disabled(!chosen)
                }
            }
        }
    }

    private var outcome: String {
        switch extra {
        case .none:   return runs == 0 ? "Dot ball" : "\(runs) run\(runs == 1 ? "" : "s")"
        case .wide:   return "Wide" + (runs > 0 ? " +\(runs)" : "")
        case .noBall: return "No Ball" + (runs > 0 ? ", \(runs)" : "")
        case .bye:    return "\(runs) Bye\(runs == 1 ? "" : "s")"
        case .legBye: return "\(runs) Leg Bye\(runs == 1 ? "" : "s")"
        }
    }
}
