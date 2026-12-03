import AgxCore
import ArgumentParser
import Foundation

struct ProfileCommand: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "profile",
        abstract: "Profile a Metal compute kernel with hardware timestamps, threadgroup sweeps, roofline classification, and ASCII/SVG plots."
    )

    @Argument(help: "Path to a .metal source file or .metallib archive (optional when --workload JSON specifies \"input\").")
    var input: String?

    @Option(name: .long, help: "Kernel function name to profile.")
    var fn: String?

    @Option(name: .long, help: "Total thread grid dimensions W[,H[,D]] (uses dispatchThreads).")
    var threads: String?

    @Option(name: .long, help: "Threadgroup grid dimensions W[,H[,D]] (uses dispatchThreadgroups).")
    var grid: String?

    @Option(name: .long, help: "Threads per threadgroup W[,H[,D]] (e.g. 256 or 16,16).")
    var tg: String?

    @Option(name: .long, parsing: .singleValue, help: "Buffer specification <idx>:<spec> (e.g. 0:f32[1048576], 1:f16[1024,1024], 2:bytes=64M, 3:u32=4096).")
    var buffer: [String] = []

    @Option(name: .long, parsing: .singleValue, help: "Dynamic threadgroup memory <idx>:<bytes> (e.g. 0:16K).")
    var tgMem: [String] = []

    @Option(name: .long, help: "Buffer initialization mode: zeros, ones, random, arange (default: random).")
    var `init`: String?

    @Option(name: .long, help: "Path to a JSON workload specification file.")
    var workload: String?

    @Option(name: .long, help: "Number of warmup dispatches before timing (default: 10).")
    var warmup: Int?

    @Option(name: .long, help: "Number of timed GPU dispatches (default: 50).")
    var iters: Int?

    @Flag(name: .long, help: "Sweep 1D/2D threadgroup sizes up to maxTotalThreadsPerThreadgroup.")
    var sweepTg: Bool = false

    @Option(name: .long, help: "Explicit total memory bytes transferred per dispatch (overrides automatic estimate).")
    var bytes: Double?

    @Option(name: .long, help: "Explicit total FLOPs executed per dispatch (overrides static AIR estimate).")
    var flops: Double?

    @Option(name: .long, help: "Roofline precision ceiling: fp32, fp16, bf16, mma_fp16, mma_fp32.")
    var precision: String?

    @Option(name: [.customShort("I"), .long], parsing: .singleValue, help: "Additional include search path for .metal compilation.")
    var include: [String] = []

    @Option(name: [.customShort("D"), .long], parsing: .singleValue, help: "Preprocessor macro definition (NAME or NAME=VALUE).")
    var define: [String] = []

    @Option(name: .long, help: "Metal language standard (e.g. metal3.1, metal3.2).")
    var std: String?

    @Option(name: [.customShort("O"), .long], help: "Optimization level (O0, O1, O2, O3; default: O2).")
    var opt: String = "O2"

    @Flag(name: .long, help: "Force fresh hardware roofline calibration instead of using cache.")
    var recalibrate: Bool = false

    @Option(name: .long, help: "Export self-contained publication-grade SVG roofline plot to this path.")
    var svg: String?

    @Option(name: [.short, .customLong("json-out")], help: "Write JSON profile snapshot to this file path.")
    var output: String?

    @Flag(name: .long, help: "Emit JSON profile snapshot to stdout.")
    var json: Bool = false

    mutating func run() throws {
        // Load optional JSON workload spec and merge with CLI overrides
        var specFile: WorkloadSpecFile?
        if let wlPath = workload {
            let data = try Data(contentsOf: URL(fileURLWithPath: wlPath))
            specFile = try JSONDecoder().decode(WorkloadSpecFile.self, from: data)
        }

        let resolvedInput = try WorkloadSpecFile.resolveInputPath(
            cliInput: input,
            workloadSpec: specFile,
            workloadPath: workload
        )

        guard let kernelName = fn ?? specFile?.fn else {
            throw AgxError.invalidConfiguration("Missing kernel function name. Pass --fn <name> or specify \"fn\" in --workload.")
        }

        let mode: DispatchMode
        let dims: Dimensions3D
        if let g = grid ?? specFile?.grid {
            mode = .grid
            dims = try Dimensions3D.parse(g)
        } else if let t = threads ?? specFile?.threads {
            mode = .threads
            dims = try Dimensions3D.parse(t)
        } else {
            mode = .threads
            dims = Dimensions3D(width: 1_048_576)
        }

        let tgDims: Dimensions3D? = try (tg ?? specFile?.tg).map(Dimensions3D.parse)

        let rawBuffers = !buffer.isEmpty ? buffer : (specFile?.buffers ?? [])
        let parsedBuffers = try rawBuffers.map(BufferBindingSpec.parse)

        let rawTGMem = !tgMem.isEmpty ? tgMem : (specFile?.tgMem ?? [])
        let parsedTGMem = try rawTGMem.map(ThreadgroupMemorySpec.parse)

        let initStr = (`init` ?? specFile?.initMode ?? "random").lowercased()
        guard let initMode = BufferInitMode(rawValue: initStr) else {
            throw AgxError.invalidConfiguration("Invalid --init '\(initStr)'. Expected zeros, ones, random, or arange.")
        }

        let precOverride: ComputePrecision?
        if let pStr = (precision ?? specFile?.precision)?.lowercased() {
            guard let p = ComputePrecision(rawValue: pStr) else {
                throw AgxError.invalidConfiguration("Invalid --precision '\(pStr)'. Expected fp32, fp16, bf16, mma_fp16, or mma_fp32.")
            }
            precOverride = p
        } else {
            precOverride = nil
        }

        let optFlag = opt.hasPrefix("-") ? opt : "-\(opt)"
        let compileOpts = AIRCompileOptions(
            optimizationLevel: optFlag,
            standard: std,
            includePaths: include,
            defines: define
        )

        // Load or calibrate roofline ceilings
        let devInfo = try GPUDeviceInfo.detectDefault()
        let ceilings: RooflineCeilings
        if !recalibrate, let cached = CalibrationCache.load(for: devInfo) {
            ceilings = cached
        } else {
            if !json {
                fputs("Calibrating hardware roofline ceilings for \(devInfo.name)...\n", stderr)
            }
            let measured = try RooflineBenchmarker.calibrate(
                config: BenchmarkConfig(warmupRuns: 4, timedRuns: 15)
            )
            _ = try? CalibrationCache.save(measured, for: devInfo)
            ceilings = measured
        }

        let request = ProfileRequest(
            inputPath: resolvedInput,
            functionName: kernelName,
            dispatchMode: mode,
            dimensions: dims,
            threadgroupSize: tgDims,
            bufferSpecs: parsedBuffers,
            tgMemorySpecs: parsedTGMem,
            initMode: initMode,
            warmupRuns: warmup ?? specFile?.warmup ?? 10,
            timedRuns: iters ?? specFile?.iters ?? 50,
            sweepThreadgroup: sweepTg,
            explicitBytes: bytes ?? specFile?.bytes,
            explicitFLOPs: flops ?? specFile?.flops,
            precisionOverride: precOverride,
            compileOptions: compileOpts
        )

        let report = try MetalRunner.profile(request: request, ceilings: ceilings)

        if let svgPath = svg {
            let svgContent = RooflinePlotter.renderSVG(report: report)
            try svgContent.write(toFile: svgPath, atomically: true, encoding: .utf8)
        }

        if let outPath = output {
            let jsonContent = try ReportFormatter.encodeJSON(report)
            try jsonContent.write(toFile: outPath, atomically: true, encoding: .utf8)
        }

        if json {
            print(try ReportFormatter.encodeJSON(report))
        } else {
            print(ReportFormatter.formatProfileReport(report))
            if let svgPath = svg {
                print("\nSaved SVG roofline: \(svgPath)")
            }
            if let outPath = output {
                print("Saved JSON snapshot: \(outPath)")
            }
        }
    }
}
