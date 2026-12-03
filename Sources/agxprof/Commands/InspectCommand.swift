import AgxCore
import ArgumentParser
import Foundation

struct InspectCommand: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "inspect",
        abstract: "Analyze LLVM AIR static instructions, memory spaces, spill risk, and Metal pipeline limits."
    )

    @Argument(help: "Path to a .metal source file, .air bitcode file, or .metallib archive.")
    var input: String

    @Option(name: .long, help: "Filter analysis to a specific kernel function name.")
    var fn: String?

    @Option(name: [.customShort("I"), .long], parsing: .singleValue, help: "Additional include search path for .metal compilation.")
    var include: [String] = []

    @Flag(name: .long, help: "Emit machine-readable JSON.")
    var json: Bool = false

    mutating func run() throws {
        let extraFlags = include.flatMap { ["-I", $0] }
        let ir = try AIRAnalyzer.emitTextualIR(inputPath: input, extraCompilerFlags: extraFlags)
        let analyses = AIRAnalyzer.parse(textualIR: ir, functionFilter: fn)

        guard !analyses.isEmpty else {
            throw AgxError.functionNotFound(fn ?? "<any>")
        }

        if json {
            print(try ReportFormatter.encodeJSON(analyses))
            return
        }

        for analysis in analyses {
            print(ReportFormatter.formatAIRSummary(analysis))
            if URL(fileURLWithPath: input).pathExtension.lowercased() == "metal",
               let source = try? String(contentsOfFile: input, encoding: .utf8),
               let refl = try? MetalRunner.inspectPipeline(source: source, functionName: analysis.name) {
                let tgKB = String(format: "%.1f KB", Double(refl.staticThreadgroupMemoryLength) / 1024.0)
                print("  Pipeline:      maxTG=\(refl.maxTotalThreadsPerThreadgroup) | simdWidth=\(refl.threadExecutionWidth) | staticTGMem=\(tgKB) | buffers=\(refl.bufferBindings.count)")
            }
        }
    }
}
