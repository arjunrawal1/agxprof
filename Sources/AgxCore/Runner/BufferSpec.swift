import Foundation
import Metal

public enum BufferInitMode: String, Codable, Sendable, CaseIterable {
    case zeros
    case ones
    case random
    case arange
}

public enum BufferDataSpec: Codable, Sendable, Equatable {
    case array(dtype: String, elementCount: Int)
    case rawBytes(Int)
    case scalarU32([UInt32])
    case scalarI32([Int32])
    case scalarU64([UInt64])
    case scalarF32([Float])
    case scalarF16([Float])
    case packedStruct([UInt8])

    public var byteLength: Int {
        switch self {
        case .array(let dtype, let count):
            return max(16, count * Self.elementSize(for: dtype))
        case .rawBytes(let n):
            return max(16, n)
        case .scalarU32(let vals):
            return max(4, vals.count * 4)
        case .scalarI32(let vals):
            return max(4, vals.count * 4)
        case .scalarU64(let vals):
            return max(8, vals.count * 8)
        case .scalarF32(let vals):
            return max(4, vals.count * 4)
        case .scalarF16(let vals):
            return max(2, vals.count * 2)
        case .packedStruct(let bytes):
            return max(4, bytes.count)
        }
    }

    public var isConstantScalar: Bool {
        switch self {
        case .array, .rawBytes:
            return false
        case .scalarU32, .scalarI32, .scalarU64, .scalarF32, .scalarF16, .packedStruct:
            return true
        }
    }

    public static func elementSize(for dtype: String) -> Int {
        switch dtype.lowercased() {
        case "f32", "float", "i32", "int", "u32", "uint": return 4
        case "f32x2", "float2", "i32x2", "u32x2": return 8
        case "f32x4", "float4", "i32x4", "u32x4": return 16
        case "f16", "half", "bf16", "bfloat", "i16", "short", "u16", "ushort": return 2
        case "f16x2", "half2", "bf16x2", "bfloat2": return 4
        case "f16x4", "half4", "bf16x4", "bfloat4": return 8
        case "f64", "double", "i64", "long", "u64", "ulong": return 8
        case "i8", "char", "u8", "uchar": return 1
        default: return 4
        }
    }
}

public struct BufferBindingSpec: Codable, Sendable, Equatable {
    public let index: Int
    public let spec: BufferDataSpec

    public init(index: Int, spec: BufferDataSpec) {
        self.index = index
        self.spec = spec
    }

    /// Parses `<idx>:<spec>` such as `0:f32[1048576]`, `1:f16[1024,1024]`, `2:bytes=64M`, `3:u32=4096`, `4:f32=1.0`.
    public static func parse(_ raw: String) throws -> BufferBindingSpec {
        let parts = raw.split(separator: ":", maxSplits: 1).map(String.init)
        guard parts.count == 2, let idx = Int(parts[0]), idx >= 0 else {
            throw AgxError.invalidConfiguration("Invalid --buffer '\(raw)'. Expected '<index>:<spec>' (e.g. 0:f32[1048576] or 3:u32=4096).")
        }
        let body = parts[1].trimmingCharacters(in: .whitespaces)

        // Array form: dtype[D0,D1,...]
        if let open = body.firstIndex(of: "["), body.hasSuffix("]") {
            let dtype = String(body[..<open]).lowercased()
            let dimsStr = String(body[body.index(after: open)..<body.index(before: body.endIndex)])
            let dims = try dimsStr.split(separator: ",").map { token -> Int in
                guard let v = parseSizeToken(String(token)), v > 0 else {
                    throw AgxError.invalidConfiguration("Invalid dimension '\(token)' in buffer spec '\(raw)'.")
                }
                return v
            }
            guard !dims.isEmpty else {
                throw AgxError.invalidConfiguration("Empty dimensions in buffer spec '\(raw)'.")
            }
            let totalElements = dims.reduce(1, *)
            return BufferBindingSpec(index: idx, spec: .array(dtype: dtype, elementCount: totalElements))
        }

        // Key=Value form: bytes=N, u32=V1,V2, f32=1.0, etc.
        let kv = body.split(separator: "=", maxSplits: 1).map(String.init)
        guard kv.count == 2 else {
            throw AgxError.invalidConfiguration("Invalid buffer spec '\(raw)'. Expected dtype[dims], bytes=N, or type=val.")
        }
        let kind = kv[0].lowercased()
        let valStr = kv[1]

        if kind == "bytes" {
            guard let n = parseSizeToken(valStr), n > 0 else {
                throw AgxError.invalidConfiguration("Invalid byte size '\(valStr)' in '\(raw)'.")
            }
            return BufferBindingSpec(index: idx, spec: .rawBytes(n))
        }

        let tokens = valStr.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
        switch kind {
        case "u32", "uint", "u32x2", "u32x3", "u32x4":
            let vals = try tokens.map { tok -> UInt32 in
                guard let v = UInt32(tok) else {
                    throw AgxError.invalidConfiguration("Invalid u32 value '\(tok)' in '\(raw)'.")
                }
                return v
            }
            return BufferBindingSpec(index: idx, spec: .scalarU32(vals))
        case "i32", "int", "i32x2", "i32x3", "i32x4":
            let vals = try tokens.map { tok -> Int32 in
                guard let v = Int32(tok) else {
                    throw AgxError.invalidConfiguration("Invalid i32 value '\(tok)' in '\(raw)'.")
                }
                return v
            }
            return BufferBindingSpec(index: idx, spec: .scalarI32(vals))
        case "u64", "ulong":
            let vals = try tokens.map { tok -> UInt64 in
                guard let v = UInt64(tok) else {
                    throw AgxError.invalidConfiguration("Invalid u64 value '\(tok)' in '\(raw)'.")
                }
                return v
            }
            return BufferBindingSpec(index: idx, spec: .scalarU64(vals))
        case "f32", "float", "f32x2", "f32x3", "f32x4":
            let vals = try tokens.map { tok -> Float in
                guard let v = Float(tok) else {
                    throw AgxError.invalidConfiguration("Invalid f32 value '\(tok)' in '\(raw)'.")
                }
                return v
            }
            return BufferBindingSpec(index: idx, spec: .scalarF32(vals))
        case "f16", "half":
            let vals = try tokens.map { tok -> Float in
                guard let v = Float(tok) else {
                    throw AgxError.invalidConfiguration("Invalid f16 value '\(tok)' in '\(raw)'.")
                }
                return v
            }
            return BufferBindingSpec(index: idx, spec: .scalarF16(vals))
        case "struct":
            var bytes: [UInt8] = []
            for tok in tokens {
                let field = tok.split(separator: ":", maxSplits: 1).map { $0.trimmingCharacters(in: .whitespaces) }
                guard field.count == 2 else {
                    throw AgxError.invalidConfiguration("Invalid struct field '\(tok)' in '\(raw)'. Expected type:value (e.g. u32:4096,f32:1e-5).")
                }
                let fType = field[0].lowercased()
                let fVal = field[1]
                switch fType {
                case "u32", "uint":
                    guard let v = UInt32(fVal) else { throw AgxError.invalidConfiguration("Invalid u32 '\(fVal)' in '\(raw)'.") }
                    alignBytes(&bytes, to: 4)
                    withUnsafeBytes(of: v) { bytes.append(contentsOf: $0) }
                case "i32", "int":
                    guard let v = Int32(fVal) else { throw AgxError.invalidConfiguration("Invalid i32 '\(fVal)' in '\(raw)'.") }
                    alignBytes(&bytes, to: 4)
                    withUnsafeBytes(of: v) { bytes.append(contentsOf: $0) }
                case "f32", "float":
                    guard let v = Float(fVal) else { throw AgxError.invalidConfiguration("Invalid f32 '\(fVal)' in '\(raw)'.") }
                    alignBytes(&bytes, to: 4)
                    withUnsafeBytes(of: v) { bytes.append(contentsOf: $0) }
                case "u64", "ulong":
                    guard let v = UInt64(fVal) else { throw AgxError.invalidConfiguration("Invalid u64 '\(fVal)' in '\(raw)'.") }
                    alignBytes(&bytes, to: 8)
                    withUnsafeBytes(of: v) { bytes.append(contentsOf: $0) }
                case "f16", "half":
                    guard let v = Float(fVal) else { throw AgxError.invalidConfiguration("Invalid f16 '\(fVal)' in '\(raw)'.") }
                    alignBytes(&bytes, to: 2)
                    let h = Float16(v)
                    withUnsafeBytes(of: h) { bytes.append(contentsOf: $0) }
                default:
                    throw AgxError.invalidConfiguration("Unsupported struct field type '\(fType)' in '\(raw)'.")
                }
            }
            return BufferBindingSpec(index: idx, spec: .packedStruct(bytes))
        default:
            throw AgxError.invalidConfiguration("Unsupported scalar type '\(kind)' in '\(raw)'.")
        }
    }

    private static func alignBytes(_ bytes: inout [UInt8], to alignment: Int) {
        let rem = bytes.count % alignment
        if rem != 0 {
            bytes.append(contentsOf: repeatElement(UInt8(0), count: alignment - rem))
        }
    }

    public static func parseSizeToken(_ raw: String) -> Int? {
        let s = raw.trimmingCharacters(in: .whitespaces).uppercased()
        if s.hasSuffix("GB") || s.hasSuffix("G") {
            let num = s.hasSuffix("GB") ? String(s.dropLast(2)) : String(s.dropLast())
            return Int(num).map { $0 * 1024 * 1024 * 1024 }
        }
        if s.hasSuffix("MB") || s.hasSuffix("M") {
            let num = s.hasSuffix("MB") ? String(s.dropLast(2)) : String(s.dropLast())
            return Int(num).map { $0 * 1024 * 1024 }
        }
        if s.hasSuffix("KB") || s.hasSuffix("K") {
            let num = s.hasSuffix("KB") ? String(s.dropLast(2)) : String(s.dropLast())
            return Int(num).map { $0 * 1024 }
        }
        return Int(s)
    }
}

public struct ThreadgroupMemorySpec: Codable, Sendable, Equatable {
    public let index: Int
    public let bytes: Int

    public init(index: Int, bytes: Int) {
        self.index = index
        self.bytes = bytes
    }

    public static func parse(_ raw: String) throws -> ThreadgroupMemorySpec {
        let parts = raw.split(separator: ":", maxSplits: 1).map(String.init)
        guard parts.count == 2,
              let idx = Int(parts[0]), idx >= 0,
              let bytes = BufferBindingSpec.parseSizeToken(parts[1]), bytes > 0
        else {
            throw AgxError.invalidConfiguration("Invalid --tg-mem '\(raw)'. Expected '<index>:<bytes>' (e.g. 0:16K or 0:16384).")
        }
        return ThreadgroupMemorySpec(index: idx, bytes: bytes)
    }
}

public struct Dimensions3D: Codable, Sendable, Equatable {
    public let width: Int
    public let height: Int
    public let depth: Int

    public var total: Int { width * height * depth }
    public var mtlSize: MTLSize { MTLSize(width: width, height: height, depth: depth) }

    public var label: String {
        if depth > 1 { return "(\(width), \(height), \(depth))" }
        if height > 1 { return "(\(width), \(height), 1)" }
        return "(\(width), 1, 1)"
    }

    public init(width: Int, height: Int = 1, depth: Int = 1) {
        self.width = max(1, width)
        self.height = max(1, height)
        self.depth = max(1, depth)
    }

    public static func parse(_ raw: String) throws -> Dimensions3D {
        let tokens = raw.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }
        guard (1...3).contains(tokens.count) else {
            throw AgxError.invalidConfiguration("Invalid dimensions '\(raw)'. Expected W, W,H, or W,H,D.")
        }
        let ints = try tokens.map { tok -> Int in
            guard let v = BufferBindingSpec.parseSizeToken(tok), v > 0 else {
                throw AgxError.invalidConfiguration("Invalid dimension value '\(tok)' in '\(raw)'.")
            }
            return v
        }
        return Dimensions3D(
            width: ints[0],
            height: ints.count > 1 ? ints[1] : 1,
            depth: ints.count > 2 ? ints[2] : 1
        )
    }
}

public struct WorkloadSpecFile: Codable, Sendable {
    public let input: String?
    public let fn: String?
    public let threads: String?
    public let grid: String?
    public let tg: String?
    public let buffers: [String]?
    public let tgMem: [String]?
    public let initMode: String?
    public let bytes: Double?
    public let flops: Double?
    public let precision: String?
    public let warmup: Int?
    public let iters: Int?

    /// Resolves the kernel input path from explicit CLI `<input>` or workload JSON's `input` field.
    /// Relative paths inside a workload JSON are resolved against the workload file's directory first,
    /// then against the current working directory.
    public static func resolveInputPath(
        cliInput: String?,
        workloadSpec: WorkloadSpecFile?,
        workloadPath: String?
    ) throws -> String {
        if let cli = cliInput, !cli.isEmpty {
            return cli
        }
        guard let specInput = workloadSpec?.input, !specInput.isEmpty else {
            throw AgxError.invalidConfiguration(
                "Missing input kernel path. Pass <input> (.metal / .metallib) or specify \"input\" inside --workload JSON."
            )
        }
        if specInput.hasPrefix("/") {
            return specInput
        }
        if let wlPath = workloadPath {
            let wlDir = URL(fileURLWithPath: wlPath).deletingLastPathComponent()
            let relToWorkload = wlDir.appendingPathComponent(specInput).standardizedFileURL.path
            if FileManager.default.fileExists(atPath: relToWorkload) {
                return relToWorkload
            }
        }
        if FileManager.default.fileExists(atPath: specInput) {
            return specInput
        }
        if let wlPath = workloadPath {
            return URL(fileURLWithPath: wlPath)
                .deletingLastPathComponent()
                .appendingPathComponent(specInput)
                .standardizedFileURL.path
        }
        return specInput
    }
}

public enum BufferSynthesizer {
    public static func makeBuffer(
        device: MTLDevice,
        spec: BufferDataSpec,
        initMode: BufferInitMode
    ) throws -> MTLBuffer {
        let len = max(16, spec.byteLength)
        guard let buf = device.makeBuffer(length: len, options: .storageModeShared) else {
            throw AgxError.invalidConfiguration("Failed to allocate Metal buffer of \(len) bytes.")
        }

        switch spec {
        case .scalarU32(let vals):
            let ptr = buf.contents().bindMemory(to: UInt32.self, capacity: vals.count)
            for (i, v) in vals.enumerated() { ptr[i] = v }
        case .scalarI32(let vals):
            let ptr = buf.contents().bindMemory(to: Int32.self, capacity: vals.count)
            for (i, v) in vals.enumerated() { ptr[i] = v }
        case .scalarU64(let vals):
            let ptr = buf.contents().bindMemory(to: UInt64.self, capacity: vals.count)
            for (i, v) in vals.enumerated() { ptr[i] = v }
        case .scalarF32(let vals):
            let ptr = buf.contents().bindMemory(to: Float.self, capacity: vals.count)
            for (i, v) in vals.enumerated() { ptr[i] = v }
        case .scalarF16(let vals):
            let ptr = buf.contents().bindMemory(to: Float16.self, capacity: vals.count)
            for (i, v) in vals.enumerated() { ptr[i] = Float16(v) }
        case .packedStruct(let bytes):
            bytes.withUnsafeBytes { raw in
                if let base = raw.baseAddress {
                    memcpy(buf.contents(), base, bytes.count)
                }
            }
        case .array(let dtype, let count):
            fillArray(buf, dtype: dtype, count: count, mode: initMode)
        case .rawBytes:
            fillArray(buf, dtype: "f32", count: len / 4, mode: initMode)
        }
        return buf
    }

    /// Synthesizes a safe buffer automatically from `MTLComputePipelineReflection` when the user did not supply `--buffer` for an index.
    public static func synthesizeFromReflection(
        device: MTLDevice,
        binding: BufferBindingInfo,
        totalThreads: Int,
        initMode: BufferInitMode
    ) throws -> (buffer: MTLBuffer, isConstant: Bool) {
        if binding.dataType == "struct" || (binding.access == "read-only" && !binding.structMembers.isEmpty) {
            let size = max(16, binding.dataSize)
            guard let buf = device.makeBuffer(length: size, options: .storageModeShared) else {
                throw AgxError.invalidConfiguration("Failed to allocate constant buffer '\(binding.name)'.")
            }
            memset(buf.contents(), 0, size)
            for member in binding.structMembers {
                let ptr = buf.contents().advanced(by: member.offset)
                switch member.dataType {
                case "uint", "int":
                    ptr.storeBytes(of: UInt32(clamping: totalThreads), as: UInt32.self)
                case "float":
                    ptr.storeBytes(of: Float(1.0), as: Float.self)
                case "half":
                    ptr.storeBytes(of: Float16(1.0), as: Float16.self)
                default:
                    break
                }
            }
            return (buf, true)
        }

        // Heuristic: scalar constant buffer passed by reference (e.g. `constant float& alpha` or `constant uint& N`)
        if binding.access == "read-only" && binding.addressSpace == "constant" {
            let size = max(16, binding.dataSize)
            guard let buf = device.makeBuffer(length: size, options: .storageModeShared) else {
                throw AgxError.invalidConfiguration("Failed to allocate constant buffer '\(binding.name)'.")
            }
            if binding.dataType.contains("uint") || binding.dataType.contains("int") {
                buf.contents().storeBytes(of: UInt32(clamping: totalThreads), as: UInt32.self)
            } else if binding.dataType.contains("half") {
                buf.contents().storeBytes(of: Float16(1.0), as: Float16.self)
            } else {
                buf.contents().storeBytes(of: Float(1.0), as: Float.self)
            }
            return (buf, true)
        }

        let elemBytes = max(1, binding.dataSize)
        let count = max(1024, totalThreads)
        let dtype: String = switch binding.dataType {
        case "half", "half2", "half4": "f16"
        case "int": "i32"
        case "uint": "u32"
        default: "f32"
        }
        let byteLen = max(16, count * elemBytes)
        let buf = try makeBuffer(device: device, spec: .array(dtype: dtype, elementCount: byteLen / BufferDataSpec.elementSize(for: dtype)), initMode: initMode)
        return (buf, false)
    }

    private static func fillArray(_ buffer: MTLBuffer, dtype: String, count: Int, mode: BufferInitMode) {
        if mode == .zeros {
            memset(buffer.contents(), 0, buffer.length)
            return
        }
        let lower = dtype.lowercased()
        if lower.hasPrefix("f16") || lower.hasPrefix("half") {
            let total = buffer.length / 2
            let ptr = buffer.contents().bindMemory(to: Float16.self, capacity: total)
            var rng: UInt64 = 0x9E37_79B9_7F4A_7C15
            for i in 0..<total {
                switch mode {
                case .ones: ptr[i] = 1.0
                case .arange: ptr[i] = Float16(Float(i % 256) * 0.01)
                case .random:
                    rng = rng &* 6364136223846793005 &+ 1442695040888963407
                    let u = Float((rng >> 33) & 0xFFFF) / 65535.0
                    ptr[i] = Float16(0.1 + u * 0.9)
                case .zeros: ptr[i] = 0
                }
            }
        } else if lower.hasPrefix("i32") || lower.hasPrefix("int") {
            let total = buffer.length / 4
            let ptr = buffer.contents().bindMemory(to: Int32.self, capacity: total)
            for i in 0..<total {
                ptr[i] = mode == .ones ? 1 : Int32(i % 1024)
            }
        } else if lower.hasPrefix("u32") || lower.hasPrefix("uint") {
            let total = buffer.length / 4
            let ptr = buffer.contents().bindMemory(to: UInt32.self, capacity: total)
            for i in 0..<total {
                ptr[i] = mode == .ones ? 1 : UInt32(i % 1024)
            }
        } else {
            let total = buffer.length / 4
            let ptr = buffer.contents().bindMemory(to: Float.self, capacity: total)
            var rng: UInt64 = 0x9E37_79B9_7F4A_7C15
            for i in 0..<total {
                switch mode {
                case .ones: ptr[i] = 1.0
                case .arange: ptr[i] = Float(i % 1024) * 0.01
                case .random:
                    rng = rng &* 6364136223846793005 &+ 1442695040888963407
                    let u = Float((rng >> 33) & 0xFFFF) / 65535.0
                    ptr[i] = 0.1 + u * 0.9
                case .zeros: ptr[i] = 0
                }
            }
        }
    }
}
