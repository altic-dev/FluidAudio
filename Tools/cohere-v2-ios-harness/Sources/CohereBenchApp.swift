import SwiftUI

@main
struct CohereBenchApp: App {
    @State private var runner = BenchRunner()

    var body: some Scene {
        WindowGroup {
            VStack(alignment: .leading, spacing: 12) {
                Text("Cohere Bench").font(.title2.bold())
                Text(runner.status).font(.body.monospaced())
                ScrollView {
                    Text(runner.log).font(.caption.monospaced()).frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            .padding()
            .task { await runner.runFromLaunchArguments() }
        }
    }
}
