import Foundation
import Metal

public struct StructMemberInfo: Codable, Sendable, Equatable {
    public let name: String
    public let dataType: String
    public let offset: Int

    public init(name: String, dataType: String, offset: Int) {
        self.name = name
        self.dataType = dataType
        self.offset = offset
    }
}

public struct BufferBindingInfo: Codable, Sendable, Equatable {
    public let index: Int
    public let name: String
    public let access: String
    public let addressSpace: String
    public let dataType: String
    public let alignment: Int
    public let dataSize: Int
    public let structMembers: [StructMemberInfo]

    public init(
        index: Int,
        name: String,
        access: String,
        addressSpace: String = "device",
        dataType: String,
        alignment: Int,
        dataSize: Int,
        structMembers: [StructMemberInfo] = []
    ) {
        self.index = index
        self.name = name
        self.access = access
        self.addressSpace = addressSpace
        self.dataType = dataType
        self.alignment = alignment
        self.dataSize = dataSize
        self.structMembers = structMembers
    }
}

public struct PipelineReflectionInfo: Codable, Sendable, Equatable {
    public let functionName: String
    public let maxTotalThreadsPerThreadgroup: Int
    public let threadExecutionWidth: Int
    public let staticThreadgroupMemoryLength: Int
    public let bufferBindings: [BufferBindingInfo]

    public init(
        functionName: String,
        maxTotalThreadsPerThreadgroup: Int,
        threadExecutionWidth: Int,
        staticThreadgroupMemoryLength: Int,
        bufferBindings: [BufferBindingInfo]
    ) {
        self.functionName = functionName
        self.maxTotalThreadsPerThreadgroup = maxTotalThreadsPerThreadgroup
        self.threadExecutionWidth = threadExecutionWidth
        self.staticThreadgroupMemoryLength = staticThreadgroupMemoryLength
        self.bufferBindings = bufferBindings
    }
}

public struct TimingSummary: Codable, Sendable, Equatable {
    public let samples: Int
    public let batchSize: Int
    public let minMs: Double
    public let p5Ms: Double
    public let medianMs: Double
    public let meanMs: Double
    public let p95Ms: Double
    public let maxMs: Double
    public let stdDevMs: Double
    public let cvPercent: Double
    public let cpuScheduleOverheadMs: Double
    public let timingSource: String

    public var hasHighJitter: Bool { cvPercent > 10.0 }

    public init(
        samples: Int,
        batchSize: Int = 1,
        minMs: Double,
        p5Ms: Double,
        medianMs: Double,
        meanMs: Double,
        p95Ms: Double,
        maxMs: Double,
        stdDevMs: Double,
        cvPercent: Double,
        cpuScheduleOverheadMs: Double,
        timingSource: String = "stage-boundary-counter"
    ) {
        self.samples = samples
        self.batchSize = batchSize
        self.minMs = minMs
        self.p5Ms = p5Ms
        self.medianMs = medianMs
        self.meanMs = meanMs
        self.p95Ms = p95Ms
        self.maxMs = maxMs
        self.stdDevMs = stdDevMs
        self.cvPercent = cvPercent
        self.cpuScheduleOverheadMs = cpuScheduleOverheadMs
        self.timingSource = timingSource
    }

    public static func compute(
        gpuDurationsMs: [Double],
        cpuOverheadsMs: [Double],
        batchSize: Int = 1,
        timingSource: String = "stage-boundary-counter"
    ) -> TimingSummary {
        guard !gpuDurationsMs.isEmpty else {
            return TimingSummary(
                samples: 0,
                batchSize: batchSize,
                minMs: 0,
                p5Ms: 0,
                medianMs: 0,
                meanMs: 0,
                p95Ms: 0,
                maxMs: 0,
                stdDevMs: 0,
                cvPercent: 0,
                cpuScheduleOverheadMs: 0,
                timingSource: timingSource
            )
        }
        let sorted = gpuDurationsMs.sorted()
        let count = sorted.count
        let minVal = sorted[0]
        let maxVal = sorted[count - 1]
        let p5Index = min(count - 1, Int(Double(count - 1) * 0.05))
        let p95Index = min(count - 1, Int(Double(count - 1) * 0.95))
        let medianVal: Double = if count % 2 == 1 {
            sorted[count / 2]
        } else {
            0.5 * (sorted[count / 2 - 1] + sorted[count / 2])
        }
        let meanVal = sorted.reduce(0, +) / Double(count)
        let variance = sorted.reduce(0) { acc, x in
            let d = x - meanVal
            return acc + d * d
        } / Double(count)
        let sd = sqrt(variance)
        let cv = meanVal > 0 ? (sd / meanVal) * 100.0 : 0

        let sortedOverhead = cpuOverheadsMs.sorted()
        let medianOverhead = sortedOverhead.isEmpty ? 0 : sortedOverhead[sortedOverhead.count / 2]

        return TimingSummary(
            samples: count,
            batchSize: batchSize,
            minMs: minVal,
            p5Ms: sorted[p5Index],
            medianMs: medianVal,
            meanMs: meanVal,
            p95Ms: sorted[p95Index],
            maxMs: maxVal,
            stdDevMs: sd,
            cvPercent: cv,
            cpuScheduleOverheadMs: medianOverhead,
            timingSource: timingSource
        )
    }
}

public struct DispatchTimingSample: Sendable {
    public let gpuSeconds: Double
    public let cpuOverheadSeconds: Double
    public let usedHardwareCounters: Bool
}

public final class MetalTimestampTimer: @unchecked Sendable {
    private let device: MTLDevice
    private let sampleBuffer: MTLCounterSampleBuffer?
    private let supportsStageBoundary: Bool
    private let maxBatchSlots: Int

    public init(device: MTLDevice, maxBatchSlots: Int = 32) {
        self.device = device
        self.maxBatchSlots = maxBatchSlots
        self.supportsStageBoundary = device.supportsCounterSampling(.atStageBoundary)
        if supportsStageBoundary,
           let tsSet = device.counterSets?.first(where: { $0.name == MTLCommonCounterSet.timestamp.rawValue }) {
            let desc = MTLCounterSampleBufferDescriptor()
            desc.counterSet = tsSet
            desc.sampleCount = maxBatchSlots * 2
            desc.storageMode = .shared
            self.sampleBuffer = try? device.makeCounterSampleBuffer(descriptor: desc)
        } else {
            self.sampleBuffer = nil
        }
    }

    public func measureSingleEncoder(
        queue: MTLCommandQueue,
        encode: (MTLComputeCommandEncoder) -> Void
    ) throws -> DispatchTimingSample {
        let samples = try measureBatchedEncoders(queue: queue, batchSize: 1, encode: encode)
        guard let first = samples.first else {
            throw AgxError.invalidConfiguration("Failed to collect GPU timing sample.")
        }
        return first
    }

    /// Runs `batchSize` separate compute encoders in one command buffer, sampling hardware stage-boundary
    /// nanosecond timestamps on each encoder. On Apple Silicon, `MTLCounterResultTimestamp.timestamp` is directly in nanoseconds.
    public func measureBatchedEncoders(
        queue: MTLCommandQueue,
        batchSize: Int,
        encode: (MTLComputeCommandEncoder) -> Void
    ) throws -> [DispatchTimingSample] {
        let count = max(1, min(batchSize, maxBatchSlots))
        guard let cmd = queue.makeCommandBuffer() else {
            throw AgxError.commandQueueUnavailable
        }

        let useCounters = supportsStageBoundary && sampleBuffer != nil
        for i in 0..<count {
            let passDesc = MTLComputePassDescriptor()
            if useCounters, let sb = sampleBuffer {
                passDesc.sampleBufferAttachments[0].sampleBuffer = sb
                passDesc.sampleBufferAttachments[0].startOfEncoderSampleIndex = i * 2
                passDesc.sampleBufferAttachments[0].endOfEncoderSampleIndex = i * 2 + 1
            }
            guard let enc = cmd.makeComputeCommandEncoder(descriptor: passDesc) else {
                throw AgxError.commandQueueUnavailable
            }
            encode(enc)
            enc.endEncoding()
        }

        cmd.commit()
        cmd.waitUntilCompleted()

        if let error = cmd.error {
            throw AgxError.invalidConfiguration("Metal command buffer execution failed: \(error.localizedDescription)")
        }

        let cmdGPU = max(0, cmd.gpuEndTime - cmd.gpuStartTime)
        let cmdKernel = max(0, cmd.kernelEndTime - cmd.kernelStartTime)
        let perEncoderOverhead = max(0, cmdKernel / Double(count))

        if useCounters, let sb = sampleBuffer,
           let data = try? sb.resolveCounterRange(0..<(count * 2)) {
            let stamps = data.withUnsafeBytes {
                Array($0.bindMemory(to: MTLCounterResultTimestamp.self))
            }
            if stamps.count == count * 2 {
                var results: [DispatchTimingSample] = []
                results.reserveCapacity(count)
                for i in 0..<count {
                    let s0 = stamps[i * 2].timestamp
                    let s1 = stamps[i * 2 + 1].timestamp
                    if s0 != MTLCounterErrorValue && s1 != MTLCounterErrorValue && s1 >= s0 {
                        let ns = Double(s1 &- s0)
                        results.append(
                            DispatchTimingSample(
                                gpuSeconds: ns / 1e9,
                                cpuOverheadSeconds: perEncoderOverhead,
                                usedHardwareCounters: true
                            )
                        )
                    }
                }
                if !results.isEmpty {
                    return results
                }
            }
        }

        return [
            DispatchTimingSample(
                gpuSeconds: cmdGPU / Double(count),
                cpuOverheadSeconds: perEncoderOverhead,
                usedHardwareCounters: false
            ),
        ]
    }
}

public enum DispatchMode: String, Codable, Sendable {
    case threads
    case grid
}

public struct ProfileRequest: Sendable {
    public let inputPath: String
    public let functionName: String
    public let dispatchMode: DispatchMode
    public let dimensions: Dimensions3D
    public let threadgroupSize: Dimensions3D?
    public let bufferSpecs: [BufferBindingSpec]
    public let tgMemorySpecs: [ThreadgroupMemorySpec]
    public let initMode: BufferInitMode
    public let warmupRuns: Int
    public let timedRuns: Int
    public let sweepThreadgroup: Bool
    public let explicitBytes: Double?
    public let explicitFLOPs: Double?
    public let precisionOverride: ComputePrecision?
    public let compileOptions: AIRCompileOptions

    public init(
        inputPath: String,
        functionName: String,
        dispatchMode: DispatchMode = .threads,
        dimensions: Dimensions3D = Dimensions3D(width: 1_048_576),
        threadgroupSize: Dimensions3D? = nil,
        bufferSpecs: [BufferBindingSpec] = [],
        tgMemorySpecs: [ThreadgroupMemorySpec] = [],
        initMode: BufferInitMode = .random,
        warmupRuns: Int = 10,
        timedRuns: Int = 50,
        sweepThreadgroup: Bool = false,
        explicitBytes: Double? = nil,
        explicitFLOPs: Double? = nil,
        precisionOverride: ComputePrecision? = nil,
        compileOptions: AIRCompileOptions = AIRCompileOptions()
    ) {
        self.inputPath = inputPath
        self.functionName = functionName
        self.dispatchMode = dispatchMode
        self.dimensions = dimensions
        self.threadgroupSize = threadgroupSize
        self.bufferSpecs = bufferSpecs
        self.tgMemorySpecs = tgMemorySpecs
        self.initMode = initMode
        self.warmupRuns = warmupRuns
        self.timedRuns = timedRuns
        self.sweepThreadgroup = sweepThreadgroup
        self.explicitBytes = explicitBytes
        self.explicitFLOPs = explicitFLOPs
        self.precisionOverride = precisionOverride
        self.compileOptions = compileOptions
    }
}

public struct ProfileReport: Codable, Sendable, Equatable {
    public let schemaVersion: Int
    public let timestamp: Date
    public let device: GPUDeviceInfo
    public let ceilings: RooflineCeilings
    public let inputPath: String
    public let kernelName: String
    public let dispatchMode: DispatchMode
    public let dispatchDimensions: Dimensions3D
    public let threadgroupSize: Dimensions3D
    public let totalThreads: Int
    public let timing: TimingSummary
    public let roofline: RooflineAssessment
    public let occupancy: OccupancyEstimate
    public let reflection: PipelineReflectionInfo
    public let air: AIRKernelAnalysis?
    public let sweep: [ThreadgroupSweepEntry]?
    public let hints: [String]

    public init(
        schemaVersion: Int = 1,
        timestamp: Date = Date(),
        device: GPUDeviceInfo,
        ceilings: RooflineCeilings,
        inputPath: String,
        kernelName: String,
        dispatchMode: DispatchMode,
        dispatchDimensions: Dimensions3D,
        threadgroupSize: Dimensions3D,
        totalThreads: Int,
        timing: TimingSummary,
        roofline: RooflineAssessment,
        occupancy: OccupancyEstimate,
        reflection: PipelineReflectionInfo,
        air: AIRKernelAnalysis?,
        sweep: [ThreadgroupSweepEntry]?,
        hints: [String]
    ) {
        self.schemaVersion = schemaVersion
        self.timestamp = timestamp
        self.device = device
        self.ceilings = ceilings
        self.inputPath = inputPath
        self.kernelName = kernelName
        self.dispatchMode = dispatchMode
        self.dispatchDimensions = dispatchDimensions
        self.threadgroupSize = threadgroupSize
        self.totalThreads = totalThreads
        self.timing = timing
        self.roofline = roofline
        self.occupancy = occupancy
        self.reflection = reflection
        self.air = air
        self.sweep = sweep
        self.hints = hints
    }
}

public enum MetalRunner {
    public static func loadLibrary(
        inputPath: String,
        device: MTLDevice,
        compileOptions: AIRCompileOptions = AIRCompileOptions()
    ) throws -> MTLLibrary {
        let url = URL(fileURLWithPath: inputPath)
        let ext = url.pathExtension.lowercased()
        switch ext {
        case "metallib":
            do {
                return try device.makeLibrary(URL: url)
            } catch {
                throw AgxError.compilationFailed(error.localizedDescription)
            }
        case "metal":
            let source = try String(contentsOfFile: inputPath, encoding: .utf8)
            let mtlOpts = MTLCompileOptions()
            if !compileOptions.defines.isEmpty {
                var macros: [String: NSObject] = [:]
                for d in compileOptions.defines {
                    let kv = d.split(separator: "=", maxSplits: 1).map(String.init)
                    macros[kv[0]] = (kv.count > 1 ? kv[1] : "1") as NSString
                }
                mtlOpts.preprocessorMacros = macros
            }
            // If include paths are provided, compile via xcrun metal -> temp metallib so #include works cleanly
            if !compileOptions.includePaths.isEmpty {
                return try compileViaXcrunToLibrary(inputPath: inputPath, device: device, options: compileOptions)
            }
            do {
                return try device.makeLibrary(source: source, options: mtlOpts)
            } catch {
                throw AgxError.compilationFailed(error.localizedDescription)
            }
        default:
            throw AgxError.unsupportedInputFormat(inputPath)
        }
    }

    private static func compileViaXcrunToLibrary(
        inputPath: String,
        device: MTLDevice,
        options: AIRCompileOptions
    ) throws -> MTLLibrary {
        let tmpDir = FileManager.default.temporaryDirectory
        let base = "agxprof-\(UUID().uuidString)"
        let airURL = tmpDir.appendingPathComponent("\(base).air")
        let libURL = tmpDir.appendingPathComponent("\(base).metallib")
        defer {
            try? FileManager.default.removeItem(at: airURL)
            try? FileManager.default.removeItem(at: libURL)
        }

        try runProcess("/usr/bin/xcrun", args: ["metal", "-c"] + options.compilerFlags + [inputPath, "-o", airURL.path])
        try runProcess("/usr/bin/xcrun", args: ["metallib", airURL.path, "-o", libURL.path])
        return try device.makeLibrary(URL: libURL)
    }

    public static func inspectPipeline(
        source: String,
        functionName: String,
        device: MTLDevice? = nil
    ) throws -> PipelineReflectionInfo {
        guard let dev = device ?? MTLCreateSystemDefaultDevice() else {
            throw AgxError.noMetalDevice
        }
        let library: MTLLibrary
        do {
            library = try dev.makeLibrary(source: source, options: nil)
        } catch {
            throw AgxError.compilationFailed(error.localizedDescription)
        }
        return try inspectPipeline(library: library, functionName: functionName, device: dev)
    }

    public static func inspectPipeline(
        inputPath: String,
        functionName: String,
        compileOptions: AIRCompileOptions = AIRCompileOptions(),
        device: MTLDevice? = nil
    ) throws -> PipelineReflectionInfo {
        guard let dev = device ?? MTLCreateSystemDefaultDevice() else {
            throw AgxError.noMetalDevice
        }
        let library = try loadLibrary(inputPath: inputPath, device: dev, compileOptions: compileOptions)
        return try inspectPipeline(library: library, functionName: functionName, device: dev)
    }

    public static func inspectPipeline(
        library: MTLLibrary,
        functionName: String,
        device: MTLDevice
    ) throws -> PipelineReflectionInfo {
        guard let fn = library.makeFunction(name: functionName) else {
            throw AgxError.functionNotFound(functionName)
        }
        let (_, refl) = try buildPipeline(device: device, function: fn, functionName: functionName)
        return refl
    }

    private static func buildPipeline(
        device: MTLDevice,
        function: MTLFunction,
        functionName: String
    ) throws -> (MTLComputePipelineState, PipelineReflectionInfo) {
        let desc = MTLComputePipelineDescriptor()
        desc.computeFunction = function
        var reflection: MTLComputePipelineReflection?
        let pso = try device.makeComputePipelineState(
            descriptor: desc,
            options: [.bindingInfo, .bufferTypeInfo],
            reflection: &reflection
        )

        var buffers: [BufferBindingInfo] = []
        if let refl = reflection {
            for binding in refl.bindings {
                if let buf = binding as? MTLBufferBinding {
                    let members: [StructMemberInfo] = buf.bufferStructType?.members.map { m in
                        StructMemberInfo(
                            name: m.name,
                            dataType: describeDataType(m.dataType),
                            offset: m.offset
                        )
                    } ?? []

                    let addrSpace: String
                    if buf.bufferStructType != nil || (buf.access == .readOnly && buf.bufferPointerType == nil) {
                        addrSpace = "constant"
                    } else if let ptr = buf.bufferPointerType {
                        addrSpace = ptr.elementIsArgumentBuffer ? "argument" : "device"
                    } else {
                        addrSpace = "device"
                    }

                    buffers.append(
                        BufferBindingInfo(
                            index: buf.index,
                            name: buf.name,
                            access: describeAccess(buf.access),
                            addressSpace: addrSpace,
                            dataType: describeDataType(buf.bufferDataType),
                            alignment: buf.bufferAlignment,
                            dataSize: buf.bufferDataSize,
                            structMembers: members
                        )
                    )
                }
            }
        }

        let info = PipelineReflectionInfo(
            functionName: functionName,
            maxTotalThreadsPerThreadgroup: pso.maxTotalThreadsPerThreadgroup,
            threadExecutionWidth: pso.threadExecutionWidth,
            staticThreadgroupMemoryLength: pso.staticThreadgroupMemoryLength,
            bufferBindings: buffers.sorted { $0.index < $1.index }
        )
        return (pso, info)
    }

    public static func profile(
        request: ProfileRequest,
        ceilings: RooflineCeilings,
        device: MTLDevice? = nil
    ) throws -> ProfileReport {
        guard let dev = device ?? MTLCreateSystemDefaultDevice() else {
            throw AgxError.noMetalDevice
        }
        guard let queue = dev.makeCommandQueue() else {
            throw AgxError.commandQueueUnavailable
        }

        let devInfo = GPUDeviceInfo.detect(from: dev)
        let library = try loadLibrary(
            inputPath: request.inputPath,
            device: dev,
            compileOptions: request.compileOptions
        )
        guard let fn = library.makeFunction(name: request.functionName) else {
            throw AgxError.functionNotFound(request.functionName)
        }
        let (pso, refl) = try buildPipeline(device: dev, function: fn, functionName: request.functionName)

        // Run AIR static analysis (best-effort; succeeds whenever xcrun metal / metal-objdump is present)
        let airAnalysis: AIRKernelAnalysis? = {
            guard let ir = try? AIRAnalyzer.emitTextualIR(inputPath: request.inputPath, options: request.compileOptions) else {
                return nil
            }
            return AIRAnalyzer.parse(textualIR: ir, functionFilter: request.functionName).first
        }()

        // Determine default threadgroup size
        let maxTG = pso.maxTotalThreadsPerThreadgroup
        let defaultTG: Dimensions3D
        if let explicitTG = request.threadgroupSize {
            guard explicitTG.total <= maxTG else {
                throw AgxError.invalidConfiguration("Requested threadgroup size \(explicitTG.label) (\(explicitTG.total) threads) exceeds pipeline maxTotalThreadsPerThreadgroup (\(maxTG)).")
            }
            defaultTG = explicitTG
        } else if request.dimensions.height > 1 {
            let side = maxTG >= 256 ? 16 : 8
            defaultTG = Dimensions3D(width: side, height: side, depth: 1)
        } else {
            defaultTG = Dimensions3D(width: min(256, maxTG), height: 1, depth: 1)
        }

        let totalThreads: Int = switch request.dispatchMode {
        case .threads: request.dimensions.total
        case .grid: request.dimensions.total * defaultTG.total
        }

        // Bind user-specified buffers + auto-synthesize any remaining reflected buffers
        var boundBuffers: [Int: (buffer: MTLBuffer, isConstant: Bool, access: String)] = [:]
        for spec in request.bufferSpecs {
            let buf = try BufferSynthesizer.makeBuffer(device: dev, spec: spec.spec, initMode: request.initMode)
            let access = refl.bufferBindings.first(where: { $0.index == spec.index })?.access ?? "read-write"
            boundBuffers[spec.index] = (buf, spec.spec.isConstantScalar, access)
        }
        for binding in refl.bufferBindings where boundBuffers[binding.index] == nil {
            let (buf, isConst) = try BufferSynthesizer.synthesizeFromReflection(
                device: dev,
                binding: binding,
                totalThreads: totalThreads,
                initMode: request.initMode
            )
            boundBuffers[binding.index] = (buf, isConst, binding.access)
        }

        // Compute working set and estimated bytes / FLOPs
        let deviceFootprintBytes = boundBuffers.values
            .filter { !$0.isConstant }
            .reduce(0) { acc, entry in
                let mult = (entry.access == "read-write") ? 2 : 1
                return acc + entry.buffer.length * mult
            }
        let workingSetBytes = boundBuffers.values
            .filter { !$0.isConstant }
            .reduce(0) { $0 + $1.buffer.length }

        let (effectiveBytes, bytesSource): (Double, String)
        if let b = request.explicitBytes {
            effectiveBytes = b
            bytesSource = "explicit (--bytes)"
        } else if deviceFootprintBytes > 0 {
            effectiveBytes = Double(deviceFootprintBytes)
            bytesSource = "estimated (buffer footprint)"
        } else if let air = airAnalysis, air.memory.estimatedDeviceBytes > 0 {
            effectiveBytes = Double(air.memory.estimatedDeviceBytes) * Double(totalThreads)
            bytesSource = "estimated (static AIR)"
        } else {
            effectiveBytes = 0
            bytesSource = "unavailable"
        }

        let (effectiveFLOPs, flopsSource): (Double, String)
        if let f = request.explicitFLOPs {
            effectiveFLOPs = f
            flopsSource = "explicit (--flops)"
        } else if let air = airAnalysis, air.instructions.estimatedStaticFLOPs > 0 {
            effectiveFLOPs = air.instructions.estimatedStaticFLOPs * Double(totalThreads)
            flopsSource = air.hasLoops
                ? "estimated (static AIR, unexpanded loops)"
                : "estimated (static AIR)"
        } else {
            effectiveFLOPs = 0
            flopsSource = "unavailable"
        }

        let precision = request.precisionOverride ?? airAnalysis?.instructions.dominantPrecision ?? .fp32
        let dynamicTGBytes = request.tgMemorySpecs.reduce(0) { $0 + $1.bytes }
        let timer = MetalTimestampTimer(device: dev)

        func runTimed(tg: Dimensions3D, warmup: Int, iters: Int) throws -> TimingSummary {
            let encodeDispatch: (MTLComputeCommandEncoder) -> Void = { enc in
                enc.setComputePipelineState(pso)
                for (idx, entry) in boundBuffers {
                    enc.setBuffer(entry.buffer, offset: 0, index: idx)
                }
                for tgMem in request.tgMemorySpecs {
                    enc.setThreadgroupMemoryLength(tgMem.bytes, index: tgMem.index)
                }
                switch request.dispatchMode {
                case .threads:
                    enc.dispatchThreads(request.dimensions.mtlSize, threadsPerThreadgroup: tg.mtlSize)
                case .grid:
                    enc.dispatchThreadgroups(request.dimensions.mtlSize, threadsPerThreadgroup: tg.mtlSize)
                }
            }

            // Warmup dispatches
            for _ in 0..<warmup {
                guard let cmd = queue.makeCommandBuffer(),
                      let enc = cmd.makeComputeCommandEncoder()
                else { throw AgxError.commandQueueUnavailable }
                encodeDispatch(enc)
                enc.endEncoding()
                cmd.commit()
                cmd.waitUntilCompleted()
            }

            // Probe one dispatch to decide if sub-50µs batching is needed
            let probe = try timer.measureSingleEncoder(queue: queue, encode: encodeDispatch)
            let batchSize: Int
            if probe.gpuSeconds < 0.000_050 {
                // Target ~0.5 ms per command buffer, capped at 16 encoders
                let est = Int(ceil(0.000_500 / max(probe.gpuSeconds, 1e-6)))
                batchSize = max(4, min(16, est))
            } else {
                batchSize = 1
            }

            var gpuMs: [Double] = []
            var cpuMs: [Double] = []
            gpuMs.reserveCapacity(iters)
            cpuMs.reserveCapacity(iters)
            var usedCounters = false

            let outerCalls = max(1, (iters + batchSize - 1) / batchSize)
            for _ in 0..<outerCalls {
                let batch = try timer.measureBatchedEncoders(
                    queue: queue,
                    batchSize: batchSize,
                    encode: encodeDispatch
                )
                for s in batch {
                    gpuMs.append(s.gpuSeconds * 1000.0)
                    cpuMs.append(s.cpuOverheadSeconds * 1000.0)
                    if s.usedHardwareCounters { usedCounters = true }
                }
                if gpuMs.count >= iters { break }
            }

            let trimmedGPU = Array(gpuMs.prefix(iters))
            let trimmedCPU = Array(cpuMs.prefix(iters))
            let sourceLabel = usedCounters
                ? (batchSize > 1 ? "stage-boundary-counter (batched x\(batchSize))" : "stage-boundary-counter")
                : "command-buffer-gpu-time"
            return TimingSummary.compute(
                gpuDurationsMs: trimmedGPU,
                cpuOverheadsMs: trimmedCPU,
                batchSize: batchSize,
                timingSource: sourceLabel
            )
        }

        // Optional threadgroup sweep
        var sweepResults: [ThreadgroupSweepEntry]?
        var chosenTG = defaultTG
        var chosenTiming: TimingSummary

        if request.sweepThreadgroup {
            let candidates = buildSweepCandidates(
                is2D: request.dimensions.height > 1,
                maxTotalThreads: maxTG,
                requestedTG: defaultTG
            )
            var rawSweep: [(tg: Dimensions3D, timing: TimingSummary, occ: OccupancyEstimate)] = []
            for cand in candidates {
                let t = try runTimed(tg: cand, warmup: max(3, request.warmupRuns / 2), iters: max(15, request.timedRuns / 2))
                let occ = RooflineModel.estimateOccupancy(
                    threadsPerThreadgroup: cand.total,
                    maxTotalThreadsPerThreadgroup: maxTG,
                    threadExecutionWidth: pso.threadExecutionWidth,
                    staticThreadgroupMemoryBytes: pso.staticThreadgroupMemoryLength,
                    dynamicThreadgroupMemoryBytes: dynamicTGBytes,
                    maxThreadgroupMemoryBytes: devInfo.maxThreadgroupMemoryLength
                )
                rawSweep.append((cand, t, occ))
            }

            let baselineMs = rawSweep.first(where: { $0.tg == defaultTG })?.timing.medianMs
                ?? rawSweep.first?.timing.medianMs
                ?? 1.0

            let entries: [ThreadgroupSweepEntry] = rawSweep
                .map { item in
                    let sec = item.timing.medianMs / 1000.0
                    let bw = sec > 0 ? (effectiveBytes / sec) / 1e9 : 0
                    let tf = sec > 0 ? (effectiveFLOPs / sec) / 1e12 : 0
                    let speedup = item.timing.medianMs > 0 ? baselineMs / item.timing.medianMs : 1.0
                    return ThreadgroupSweepEntry(
                        width: item.tg.width,
                        height: item.tg.height,
                        depth: item.tg.depth,
                        medianMs: item.timing.medianMs,
                        p95Ms: item.timing.p95Ms,
                        achievedBandwidthGBs: bw,
                        achievedTFLOPs: tf,
                        theoreticalOccupancyPercent: item.occ.theoreticalOccupancyPercent,
                        speedupVsBaseline: speedup
                    )
                }
                .sorted { $0.medianMs < $1.medianMs }

            sweepResults = entries
            if let best = entries.first {
                chosenTG = Dimensions3D(width: best.width, height: best.height, depth: best.depth)
            }
            // Final full-precision timing pass at the winning TG size
            chosenTiming = try runTimed(tg: chosenTG, warmup: request.warmupRuns, iters: request.timedRuns)
        } else {
            chosenTiming = try runTimed(tg: chosenTG, warmup: request.warmupRuns, iters: request.timedRuns)
        }

        let occupancy = RooflineModel.estimateOccupancy(
            threadsPerThreadgroup: chosenTG.total,
            maxTotalThreadsPerThreadgroup: maxTG,
            threadExecutionWidth: pso.threadExecutionWidth,
            staticThreadgroupMemoryBytes: pso.staticThreadgroupMemoryLength,
            dynamicThreadgroupMemoryBytes: dynamicTGBytes,
            maxThreadgroupMemoryBytes: devInfo.maxThreadgroupMemoryLength
        )

        let assessment = RooflineModel.evaluate(
            flops: effectiveFLOPs,
            bytes: effectiveBytes,
            durationSeconds: chosenTiming.medianMs / 1000.0,
            ceilings: ceilings,
            precision: precision,
            cpuScheduleOverheadMs: chosenTiming.cpuScheduleOverheadMs,
            occupancy: occupancy,
            air: airAnalysis,
            workingSetBytes: workingSetBytes,
            bytesSource: bytesSource,
            flopsSource: flopsSource
        )

        let hints = RooflineModel.generateHints(
            assessment: assessment,
            occupancy: occupancy,
            air: airAnalysis,
            timing: chosenTiming,
            sweep: sweepResults
        )

        return ProfileReport(
            device: devInfo,
            ceilings: ceilings,
            inputPath: request.inputPath,
            kernelName: request.functionName,
            dispatchMode: request.dispatchMode,
            dispatchDimensions: request.dimensions,
            threadgroupSize: chosenTG,
            totalThreads: totalThreads,
            timing: chosenTiming,
            roofline: assessment,
            occupancy: occupancy,
            reflection: refl,
            air: airAnalysis,
            sweep: sweepResults,
            hints: hints
        )
    }

    private static func buildSweepCandidates(
        is2D: Bool,
        maxTotalThreads: Int,
        requestedTG: Dimensions3D
    ) -> [Dimensions3D] {
        var list: [Dimensions3D]
        if is2D {
            let pairs = [(8, 4), (8, 8), (16, 8), (16, 16), (32, 8), (32, 16), (32, 32)]
            list = pairs
                .filter { $0.0 * $0.1 <= maxTotalThreads }
                .map { Dimensions3D(width: $0.0, height: $0.1, depth: 1) }
        } else {
            let sizes = [32, 64, 128, 256, 512, 1024]
            list = sizes
                .filter { $0 <= maxTotalThreads }
                .map { Dimensions3D(width: $0, height: 1, depth: 1) }
        }
        if !list.contains(requestedTG) && requestedTG.total <= maxTotalThreads {
            list.append(requestedTG)
        }
        return list
    }

    private static func runProcess(_ path: String, args: [String]) throws {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: path)
        proc.arguments = args
        let errPipe = Pipe()
        proc.standardError = errPipe
        try proc.run()
        let errData = errPipe.fileHandleForReading.readDataToEndOfFile()
        proc.waitUntilExit()
        if proc.terminationStatus != 0 {
            throw AgxError.toolchainError(
                command: "\(path) \(args.joined(separator: " "))",
                exitCode: proc.terminationStatus,
                stderr: String(decoding: errData, as: UTF8.self)
            )
        }
    }

    private static func describeAccess(_ access: MTLBindingAccess) -> String {
        switch access {
        case .readOnly: return "read-only"
        case .writeOnly: return "write-only"
        case .readWrite: return "read-write"
        @unknown default: return "unknown"
        }
    }

    public static func describeDataType(_ type: MTLDataType) -> String {
        switch type {
        case .struct: return "struct"
        case .array: return "array"
        case .float: return "float"
        case .float2: return "float2"
        case .float3: return "float3"
        case .float4: return "float4"
        case .half: return "half"
        case .half2: return "half2"
        case .half3: return "half3"
        case .half4: return "half4"
        case .bfloat: return "bfloat"
        case .bfloat2: return "bfloat2"
        case .bfloat3: return "bfloat3"
        case .bfloat4: return "bfloat4"
        case .int: return "int"
        case .int2: return "int2"
        case .int3: return "int3"
        case .int4: return "int4"
        case .uint: return "uint"
        case .uint2: return "uint2"
        case .uint3: return "uint3"
        case .uint4: return "uint4"
        case .short: return "short"
        case .ushort: return "ushort"
        case .char: return "char"
        case .uchar: return "uchar"
        case .long: return "long"
        case .ulong: return "ulong"
        default: return "type(\(type.rawValue))"
        }
    }
}
