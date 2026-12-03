import Foundation
import Metal

public struct BufferBindingInfo: Codable, Sendable, Equatable {
    public let index: Int
    public let name: String
    public let access: String
    public let dataType: String
    public let alignment: Int
    public let dataSize: Int

    public init(
        index: Int,
        name: String,
        access: String,
        dataType: String,
        alignment: Int,
        dataSize: Int
    ) {
        self.index = index
        self.name = name
        self.access = access
        self.dataType = dataType
        self.alignment = alignment
        self.dataSize = dataSize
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
    public let minMs: Double
    public let medianMs: Double
    public let p95Ms: Double
    public let meanMs: Double
    public let stdDevMs: Double
    public let cpuScheduleOverheadMs: Double

    public init(
        samples: Int,
        minMs: Double,
        medianMs: Double,
        p95Ms: Double,
        meanMs: Double,
        stdDevMs: Double,
        cpuScheduleOverheadMs: Double
    ) {
        self.samples = samples
        self.minMs = minMs
        self.medianMs = medianMs
        self.p95Ms = p95Ms
        self.meanMs = meanMs
        self.stdDevMs = stdDevMs
        self.cpuScheduleOverheadMs = cpuScheduleOverheadMs
    }

    public static func compute(gpuDurationsMs: [Double], cpuOverheadsMs: [Double]) -> TimingSummary {
        guard !gpuDurationsMs.isEmpty else {
            return TimingSummary(
                samples: 0,
                minMs: 0,
                medianMs: 0,
                p95Ms: 0,
                meanMs: 0,
                stdDevMs: 0,
                cpuScheduleOverheadMs: 0
            )
        }
        let sorted = gpuDurationsMs.sorted()
        let count = sorted.count
        let minVal = sorted[0]
        let medianVal: Double = if count % 2 == 1 {
            sorted[count / 2]
        } else {
            0.5 * (sorted[count / 2 - 1] + sorted[count / 2])
        }
        let p95Index = min(count - 1, Int(Double(count - 1) * 0.95))
        let p95Val = sorted[p95Index]
        let meanVal = sorted.reduce(0, +) / Double(count)
        let variance = sorted.reduce(0) { acc, x in
            let d = x - meanVal
            return acc + d * d
        } / Double(count)

        let sortedOverhead = cpuOverheadsMs.sorted()
        let medianOverhead = sortedOverhead.isEmpty ? 0 : sortedOverhead[sortedOverhead.count / 2]

        return TimingSummary(
            samples: count,
            minMs: minVal,
            medianMs: medianVal,
            p95Ms: p95Val,
            meanMs: meanVal,
            stdDevMs: sqrt(variance),
            cpuScheduleOverheadMs: medianOverhead
        )
    }
}

public enum MetalRunner {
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
        guard let fn = library.makeFunction(name: functionName) else {
            throw AgxError.functionNotFound(functionName)
        }

        let desc = MTLComputePipelineDescriptor()
        desc.computeFunction = fn
        var reflection: MTLComputePipelineReflection?
        let pso = try dev.makeComputePipelineState(
            descriptor: desc,
            options: [.bindingInfo, .bufferTypeInfo],
            reflection: &reflection
        )

        var buffers: [BufferBindingInfo] = []
        if let refl = reflection {
            for binding in refl.bindings {
                if let buf = binding as? MTLBufferBinding {
                    buffers.append(
                        BufferBindingInfo(
                            index: buf.index,
                            name: buf.name,
                            access: describeAccess(buf.access),
                            dataType: describeDataType(buf.bufferDataType),
                            alignment: buf.bufferAlignment,
                            dataSize: buf.bufferDataSize
                        )
                    )
                }
            }
        }

        return PipelineReflectionInfo(
            functionName: functionName,
            maxTotalThreadsPerThreadgroup: pso.maxTotalThreadsPerThreadgroup,
            threadExecutionWidth: pso.threadExecutionWidth,
            staticThreadgroupMemoryLength: pso.staticThreadgroupMemoryLength,
            bufferBindings: buffers.sorted { $0.index < $1.index }
        )
    }

    private static func describeAccess(_ access: MTLBindingAccess) -> String {
        switch access {
        case .readOnly:
            return "read-only"
        case .writeOnly:
            return "write-only"
        case .readWrite:
            return "read-write"
        @unknown default:
            return "unknown"
        }
    }

    private static func describeDataType(_ type: MTLDataType) -> String {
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
        case .int: return "int"
        case .uint: return "uint"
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
