import AgxCore
import ArgumentParser
import Foundation

struct InspectResult: Codable, Sendable {
    let air: AIRKernelAnalysis
    let reflection: PipelineReflectionInfo?
}

struct InspectCommand: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "inspect",
        abstract: "Analyze LLVM AIR static instructions, memory spaces, spill risk, and Metal compute pipeline reflection."
    )

    @Argument(help: "Path to a .metal source file, .air bitcode file, .metallib archive, or .ll file.")
    var input: String

    @Option(name: .long, help: "Filter analysis to a specific kernel function name.")
    var fn: String?

    @Flag(name: .long, help: "Inspect all kernel functions in the input file (default when --fn is omitted).")
    var all: Bool = false

    @Flag(name: .long, help: "Print raw textual LLVM AIR IR.")
    var ir: Bool = false

    @Option(name: [.customShort("I"), .long], parsing: .singleValue, help: "Additional include search path for .metal compilation.")
    var include: [String] = []

    @Option(name: [.customShort("D"), .long], parsing: .singleValue, help: "Preprocessor macro definition (NAME or NAME=VALUE).")
    var define: [String] = []

    @Option(name: .long, help: "Metal language standard (e.g. metal3.1, metal3.2).")
    var std: String?

    @Option(name: [.customShort("O"), .long], help: "Optimization level (O0, O1, O2, O3; default: O2).")
    var opt: String = "O2"

    @Flag(name: .long, help: "Emit machine-readable JSON.")
    var json: Bool = false

    mutating func run() throws {
        let optFlag = opt.hasPrefix("-") ? opt : "-\(opt)"
        let compileOpts = AIRCompileOptions(
            optimizationLevel: optFlag,
            standard: std,
            includePaths: include,
            defines: define
        )

        let rawIR = try AIRAnalyzer.emitTextualIR(inputPath: input, options: compileOpts)
        if ir {
            print(rawIR)
            return
        }

        let filter = all ? nil : fn
        let analyses = AIRAnalyzer.parse(textualIR: rawIR, functionFilter: filter)
        guard !analyses.isEmpty else {
            throw AgxError.functionNotFound(fn ?? "<any>")
        }

        let ext = URL(fileURLWithPath: input).pathExtension.lowercased()
        let canReflect = (ext == "metal" || ext == "metallib")
        let maxTGMem = (try? GPUDeviceInfo.detectDefault().maxThreadgroupMemoryLength) ?? 32_768

        var combined: [InspectResult] = []
        for analysis in analyses {
            let refl: PipelineReflectionInfo? = canReflect
                ? (try? MetalRunner.inspectPipeline(inputPath: input, functionName: analysis.name, compileOptions: compileOpts))
                : nil
            combined.append(InspectResult(air: analysis, reflection: refl))
        }

        if json {
            print(try ReportFormatter.encodeJSON(combined))
            return
        }

        for (idx, item) in combined.enumerated() {
            if idx > 0 { print("") }
            print(ReportFormatter.formatAIRSummary(item.air, reflection: item.reflection, maxTGMemBytes: maxTGMem))
        }
    }
}
