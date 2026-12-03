import Foundation

public struct AIRKernelArgumentMetadata: Codable, Sendable, Equatable {
    public let argIndex: Int
    public let kind: String
    public let locationIndex: Int?
    public let addressSpace: Int?
    public let access: String?
    public let typeName: String?
    public let argName: String?
    public let typeSize: Int?
    public let isUnused: Bool

    public init(
        argIndex: Int,
        kind: String,
        locationIndex: Int?,
        addressSpace: Int?,
        access: String?,
        typeName: String?,
        argName: String?,
        typeSize: Int?,
        isUnused: Bool
    ) {
        self.argIndex = argIndex
        self.kind = kind
        self.locationIndex = locationIndex
        self.addressSpace = addressSpace
        self.access = access
        self.typeName = typeName
        self.argName = argName
        self.typeSize = typeSize
        self.isUnused = isUnused
    }
}

public struct AIRInstructionCounts: Codable, Sendable, Equatable {
    public var fp32FMA: Int = 0
    public var fp16FMA: Int = 0
    public var bf16FMA: Int = 0
    public var fp32ALU: Int = 0
    public var fp16ALU: Int = 0
    public var bf16ALU: Int = 0
    public var fpDivRem: Int = 0
    public var specialFunctions: Int = 0
    public var simdgroupMMA: Int = 0
    public var integerOps: Int = 0
    public var conversions: Int = 0
    public var threadgroupBarriers: Int = 0
    public var simdgroupBarriers: Int = 0
    public var atomics: Int = 0
    public var branches: Int = 0
    public var basicBlocks: Int = 1
    public var detectedLoops: Int = 0

    public init() {}

    public var fpFMA: Int { fp32FMA + fp16FMA + bf16FMA }
    public var fpAddSubMul: Int { fp32ALU + fp16ALU + bf16ALU }

    /// Estimated static FLOPs per thread across the function body (non-loop-expanded).
    public var estimatedStaticFLOPs: Double {
        let scalarFP = Double(fpAddSubMul + fpDivRem + specialFunctions)
        let fmaFLOPs = Double(fpFMA) * 2.0
        // Each 8x8x8 simdgroup_matrix_multiply_accumulate performs 1024 FLOPs across 32 lanes (32 FLOPs/thread).
        let mmaFLOPs = Double(simdgroupMMA) * 32.0
        return scalarFP + fmaFLOPs + mmaFLOPs
    }

    public var dominantPrecision: ComputePrecision {
        if simdgroupMMA > 0 {
            return .simdgroupMatrixFP16
        }
        let fp16Total = fp16FMA + fp16ALU
        let bf16Total = bf16FMA + bf16ALU
        let fp32Total = fp32FMA + fp32ALU
        if bf16Total > fp32Total && bf16Total >= fp16Total {
            return .bf16
        }
        if fp16Total > fp32Total {
            return .fp16
        }
        return .fp32
    }
}

public struct AIRMemoryCounts: Codable, Sendable, Equatable {
    public var deviceLoads: Int = 0
    public var deviceStores: Int = 0
    public var constantLoads: Int = 0
    public var threadgroupLoads: Int = 0
    public var threadgroupStores: Int = 0
    public var privateStackAllocas: Int = 0
    public var privateStackBytes: Int = 0
    public var privateStackLoads: Int = 0
    public var privateStackStores: Int = 0
    public var simdgroupMatrixDeviceLoads: Int = 0
    public var simdgroupMatrixDeviceStores: Int = 0
    public var simdgroupMatrixTGLoads: Int = 0
    public var simdgroupMatrixTGStores: Int = 0
    public var estimatedDeviceBytes: Int = 0

    public init() {}

    public var simdgroupMatrixLoads: Int { simdgroupMatrixDeviceLoads + simdgroupMatrixTGLoads }
    public var simdgroupMatrixStores: Int { simdgroupMatrixDeviceStores + simdgroupMatrixTGStores }

    public var hasSpillRisk: Bool {
        privateStackAllocas > 0 && (privateStackLoads > 0 || privateStackStores > 0)
    }
}

public struct AIRKernelAnalysis: Codable, Sendable, Equatable {
    public let name: String
    public let targetTriple: String?
    public let instructions: AIRInstructionCounts
    public let memory: AIRMemoryCounts
    public let totalIRInstructions: Int
    public let staticThreadgroupGlobalBytes: Int
    public let metadataArguments: [AIRKernelArgumentMetadata]

    public init(
        name: String,
        targetTriple: String?,
        instructions: AIRInstructionCounts,
        memory: AIRMemoryCounts,
        totalIRInstructions: Int,
        staticThreadgroupGlobalBytes: Int = 0,
        metadataArguments: [AIRKernelArgumentMetadata] = []
    ) {
        self.name = name
        self.targetTriple = targetTriple
        self.instructions = instructions
        self.memory = memory
        self.totalIRInstructions = totalIRInstructions
        self.staticThreadgroupGlobalBytes = staticThreadgroupGlobalBytes
        self.metadataArguments = metadataArguments
    }

    public var staticArithmeticIntensity: Double {
        guard memory.estimatedDeviceBytes > 0 else { return 0 }
        return instructions.estimatedStaticFLOPs / Double(memory.estimatedDeviceBytes)
    }

    public var hasLoops: Bool {
        instructions.detectedLoops > 0
    }

    public var staticArithmeticIntensityNote: String {
        if hasLoops {
            return "static IR body only (kernel contains \(instructions.detectedLoops) loop(s); dynamic AI depends on trip count)"
        }
        return "static IR body"
    }
}

public struct AIRCompileOptions: Sendable {
    public let optimizationLevel: String
    public let standard: String?
    public let includePaths: [String]
    public let defines: [String]

    public init(
        optimizationLevel: String = "-O2",
        standard: String? = nil,
        includePaths: [String] = [],
        defines: [String] = []
    ) {
        self.optimizationLevel = optimizationLevel
        self.standard = standard
        self.includePaths = includePaths
        self.defines = defines
    }

    public var compilerFlags: [String] {
        var flags: [String] = [optimizationLevel]
        if let std = standard, !std.isEmpty {
            flags.append(std.hasPrefix("-std=") ? std : "-std=\(std)")
        }
        for inc in includePaths {
            flags.append("-I")
            flags.append(inc)
        }
        for def in defines {
            flags.append("-D")
            flags.append(def)
        }
        return flags
    }
}

public enum AIRAnalyzer {
    /// Emits textual LLVM AIR IR for `.metal`, `.air`, `.metallib`, or `.ll` via Apple's `xcrun` Metal toolchain.
    public static func emitTextualIR(
        inputPath: String,
        options: AIRCompileOptions = AIRCompileOptions()
    ) throws -> String {
        let ext = URL(fileURLWithPath: inputPath).pathExtension.lowercased()
        switch ext {
        case "metal":
            let args = ["metal", "-S", "-emit-llvm"] + options.compilerFlags + [inputPath, "-o", "-"]
            return try runXcrun(arguments: args)
        case "air", "metallib":
            return try runXcrun(arguments: ["metal-objdump", "-d", inputPath])
        case "ll":
            return try String(contentsOfFile: inputPath, encoding: .utf8)
        default:
            throw AgxError.unsupportedInputFormat(inputPath)
        }
    }

    public static func emitTextualIR(
        inputPath: String,
        extraCompilerFlags: [String]
    ) throws -> String {
        let ext = URL(fileURLWithPath: inputPath).pathExtension.lowercased()
        switch ext {
        case "metal":
            let args = ["metal", "-O2", "-S", "-emit-llvm"] + extraCompilerFlags + [inputPath, "-o", "-"]
            return try runXcrun(arguments: args)
        case "air", "metallib":
            return try runXcrun(arguments: ["metal-objdump", "-d", inputPath])
        case "ll":
            return try String(contentsOfFile: inputPath, encoding: .utf8)
        default:
            throw AgxError.unsupportedInputFormat(inputPath)
        }
    }

    /// Parses textual LLVM AIR IR (including multi-module `metal-objdump -d` output) into per-kernel analyses.
    public static func parse(textualIR: String, functionFilter: String? = nil) -> [AIRKernelAnalysis] {
        // metal-objdump on a .metallib may concatenate multiple LLVM modules; split & parse metadata per module
        let lines = textualIR.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline).map(String.init)
        var targetTriple: String?

        // Collect static addrspace(3) globals (keyed by mangled symbol -> byte size)
        var tgGlobals: [String: Int] = [:]
        // Collect metadata nodes for !air.kernel
        var metadataNodes: [String: String] = [:]

        for rawLine in lines {
            let line = rawLine.trimmingCharacters(in: .whitespaces)
            if targetTriple == nil, line.hasPrefix("target triple = \"") {
                targetTriple = line
                    .replacingOccurrences(of: "target triple = \"", with: "")
                    .trimmingCharacters(in: CharacterSet(charactersIn: "\" "))
            } else if line.hasPrefix("@") && line.contains("addrspace(3) global ") {
                if let (sym, bytes) = parseThreadgroupGlobal(line) {
                    tgGlobals[sym] = bytes
                }
            } else if line.hasPrefix("!") && line.contains(" = ") {
                if let eq = line.range(of: " = ") {
                    let key = String(line[..<eq.lowerBound])
                    let val = String(line[eq.upperBound...])
                    metadataNodes[key] = val
                }
            }
        }

        let kernelMetadataMap = parseAirKernelMetadata(metadataNodes: metadataNodes)

        var results: [AIRKernelAnalysis] = []
        var seenNames: Set<String> = []
        var currentName: String?
        var inst = AIRInstructionCounts()
        var mem = AIRMemoryCounts()
        var totalInstructions = 0
        var seenBlocks: Set<String> = []
        var referencedGlobals: Set<String> = []

        for rawLine in lines {
            let line = rawLine.trimmingCharacters(in: .whitespaces)

            if line.hasPrefix("define ") {
                if let name = extractFunctionName(fromDefineLine: line) {
                    if (functionFilter == nil || functionFilter == name), !seenNames.contains(name) {
                        currentName = name
                        inst = AIRInstructionCounts()
                        mem = AIRMemoryCounts()
                        totalInstructions = 0
                        seenBlocks = []
                        referencedGlobals = []
                    } else {
                        currentName = nil
                    }
                }
                continue
            }

            guard let activeName = currentName else { continue }

            if line == "}" {
                let staticTGBytes = referencedGlobals.reduce(0) { acc, sym in
                    acc + (tgGlobals[sym] ?? 0)
                }
                results.append(
                    AIRKernelAnalysis(
                        name: activeName,
                        targetTriple: targetTriple,
                        instructions: inst,
                        memory: mem,
                        totalIRInstructions: totalInstructions,
                        staticThreadgroupGlobalBytes: staticTGBytes,
                        metadataArguments: kernelMetadataMap[activeName] ?? []
                    )
                )
                seenNames.insert(activeName)
                currentName = nil
                continue
            }

            if line.isEmpty || line.hasPrefix(";") {
                continue
            }

            // Detect basic block label (e.g. "16: ; preds = %3, %16")
            if let label = extractBasicBlockLabel(line) {
                inst.basicBlocks += 1
                seenBlocks.insert(label)
                continue
            }

            for sym in tgGlobals.keys where line.contains(sym) {
                referencedGlobals.insert(sym)
            }

            totalInstructions += 1
            classifyInstruction(
                line,
                seenBlocks: seenBlocks,
                instructions: &inst,
                memory: &mem
            )
        }

        return results
    }

    private static func extractBasicBlockLabel(_ line: String) -> String? {
        let codePart = line.split(separator: ";", maxSplits: 1).first.map(String.init) ?? line
        let trimmed = codePart.trimmingCharacters(in: .whitespaces)
        guard trimmed.hasSuffix(":"), !trimmed.contains(" ") else { return nil }
        return String(trimmed.dropLast())
    }

    private static func extractFunctionName(fromDefineLine line: String) -> String? {
        guard let atIdx = line.firstIndex(of: "@") else { return nil }
        let afterAt = line[line.index(after: atIdx)...]
        guard let parenIdx = afterAt.firstIndex(of: "(") else { return nil }
        return String(afterAt[..<parenIdx]).trimmingCharacters(in: CharacterSet(charactersIn: "\""))
    }

    private static func parseThreadgroupGlobal(_ line: String) -> (String, Int)? {
        guard let eq = line.range(of: " = ") else { return nil }
        let symbol = String(line[..<eq.lowerBound]).trimmingCharacters(in: .whitespaces)
        guard let globalRange = line.range(of: "global ") else { return nil }
        let afterGlobal = String(line[globalRange.upperBound...])
        let bytes = estimateTypeBytes(afterGlobal)
        return (symbol, bytes)
    }

    private static func parseAirKernelMetadata(metadataNodes: [String: String]) -> [String: [AIRKernelArgumentMetadata]] {
        guard let kernelList = metadataNodes["!air.kernel"] else { return [:] }
        var map: [String: [AIRKernelArgumentMetadata]] = [:]

        for nodeRef in extractMetadataRefs(kernelList) {
            guard let kernelEntry = metadataNodes[nodeRef] else { continue }
            guard let atIdx = kernelEntry.firstIndex(of: "@") else { continue }
            let afterAt = kernelEntry[kernelEntry.index(after: atIdx)...]
            let nameEnd = afterAt.firstIndex(where: { $0 == "," || $0 == " " || $0 == "}" }) ?? afterAt.endIndex
            let fnName = String(afterAt[..<nameEnd]).trimmingCharacters(in: CharacterSet(charactersIn: "\""))

            let refs = extractMetadataRefs(kernelEntry)
            guard let argsListRef = refs.last, let argsListVal = metadataNodes[argsListRef] else {
                continue
            }

            var args: [AIRKernelArgumentMetadata] = []
            for argRef in extractMetadataRefs(argsListVal) {
                guard let argText = metadataNodes[argRef] else { continue }
                if let parsed = parseSingleArgMetadata(argText) {
                    args.append(parsed)
                }
            }
            map[fnName] = args
        }
        return map
    }

    private static func parseSingleArgMetadata(_ text: String) -> AIRKernelArgumentMetadata? {
        // Example: !{i32 0, !"air.buffer", !"air.location_index", i32 0, i32 1, !"air.read", !"air.address_space", i32 1, !"air.arg_type_size", i32 4, !"air.arg_type_name", !"float", !"air.arg_name", !"a"}
        let idx = extractInt(after: "!{i32 ", in: text) ?? 0
        let kind: String
        if text.contains("!\"air.buffer\"") {
            kind = "buffer"
        } else if text.contains("!\"air.threadgroup\"") {
            kind = "threadgroup"
        } else if text.contains("!\"air.texture\"") {
            kind = "texture"
        } else if text.contains("!\"air.sampler\"") {
            kind = "sampler"
        } else {
            kind = extractQuotedString(after: "i32 \(idx), !\"", in: text) ?? "attribute"
        }

        let loc = extractInt(after: "!\"air.location_index\", i32 ", in: text)
        let addrSpace = extractInt(after: "!\"air.address_space\", i32 ", in: text)
        let typeSize = extractInt(after: "!\"air.arg_type_size\", i32 ", in: text)
        let typeName = extractQuotedString(after: "!\"air.arg_type_name\", !\"", in: text)
        let argName = extractQuotedString(after: "!\"air.arg_name\", !\"", in: text)
        let access: String?
        if text.contains("!\"air.read_write\"") {
            access = "read-write"
        } else if text.contains("!\"air.write\"") {
            access = "write-only"
        } else if text.contains("!\"air.read\"") {
            access = "read-only"
        } else {
            access = nil
        }

        return AIRKernelArgumentMetadata(
            argIndex: idx,
            kind: kind,
            locationIndex: loc,
            addressSpace: addrSpace,
            access: access,
            typeName: typeName,
            argName: argName,
            typeSize: typeSize,
            isUnused: text.contains("!\"air.arg_unused\"")
        )
    }

    private static func extractMetadataRefs(_ text: String) -> [String] {
        var refs: [String] = []
        var i = text.startIndex
        while i < text.endIndex {
            if text[i] == "!" {
                let next = text.index(after: i)
                if next < text.endIndex, text[next].isNumber {
                    var end = next
                    while end < text.endIndex, text[end].isNumber {
                        end = text.index(after: end)
                    }
                    refs.append(String(text[i..<end]))
                    i = end
                    continue
                }
            }
            i = text.index(after: i)
        }
        return refs
    }

    private static func extractInt(after marker: String, in text: String) -> Int? {
        guard let r = text.range(of: marker) else { return nil }
        let rest = text[r.upperBound...]
        let digits = rest.prefix(while: { $0.isNumber || $0 == "-" })
        return Int(digits)
    }

    private static func extractQuotedString(after marker: String, in text: String) -> String? {
        guard let r = text.range(of: marker) else { return nil }
        let rest = text[r.upperBound...]
        guard let endQuote = rest.firstIndex(of: "\"") else { return nil }
        return String(rest[..<endQuote])
    }

    private static func classifyInstruction(
        _ line: String,
        seenBlocks: Set<String>,
        instructions: inout AIRInstructionCounts,
        memory: inout AIRMemoryCounts
    ) {
        let rhs: String
        if let eqRange = line.range(of: " = ") {
            rhs = String(line[eqRange.upperBound...])
        } else {
            rhs = line
        }

        if rhs.hasPrefix("br ") {
            if rhs.hasPrefix("br i1 ") {
                instructions.branches += 1
            }
            if rhs.contains("!llvm.loop") {
                instructions.detectedLoops += 1
            } else {
                // Check for back-edge to an already-seen label if !llvm.loop wasn't emitted
                for blk in seenBlocks where rhs.contains("label %\(blk)") {
                    instructions.detectedLoops += 1
                    break
                }
            }
            return
        }

        if rhs.hasPrefix("alloca ") {
            memory.privateStackAllocas += 1
            memory.privateStackBytes += estimateTypeBytes(String(rhs.dropFirst("alloca ".count)))
            return
        }

        if rhs.hasPrefix("load ") {
            classifyLoad(rhs, memory: &memory)
            return
        }

        if rhs.hasPrefix("store ") {
            classifyStore(rhs, memory: &memory)
            return
        }

        if rhs.hasPrefix("fadd ") || rhs.hasPrefix("fsub ") || rhs.hasPrefix("fmul ") {
            let w = vectorWidth(in: rhs)
            if rhs.contains("bfloat") {
                instructions.bf16ALU += w
            } else if rhs.contains("half") {
                instructions.fp16ALU += w
            } else {
                instructions.fp32ALU += w
            }
            return
        }

        if rhs.hasPrefix("fdiv ") || rhs.hasPrefix("frem ") {
            instructions.fpDivRem += vectorWidth(in: rhs)
            return
        }

        if rhs.hasPrefix("fpext ") || rhs.hasPrefix("fptrunc ")
            || rhs.hasPrefix("sitofp ") || rhs.hasPrefix("uitofp ")
            || rhs.hasPrefix("fptosi ") || rhs.hasPrefix("fptoui ") {
            instructions.conversions += 1
            return
        }

        let intPrefixes = ["add ", "sub ", "mul ", "udiv ", "sdiv ", "urem ", "srem ", "shl ", "lshr ", "ashr ", "and ", "or ", "xor "]
        if intPrefixes.contains(where: { rhs.hasPrefix($0) }) {
            instructions.integerOps += 1
            return
        }

        if rhs.contains("call ") {
            classifyCall(rhs, instructions: &instructions, memory: &memory)
        }
    }

    private static func classifyLoad(_ rhs: String, memory: inout AIRMemoryCounts) {
        if rhs.contains("addrspace(1)*") {
            memory.deviceLoads += 1
            memory.estimatedDeviceBytes += estimateElementBytes(fromLoadOrStore: rhs)
        } else if rhs.contains("addrspace(2)*") {
            memory.constantLoads += 1
        } else if rhs.contains("addrspace(3)*") {
            memory.threadgroupLoads += 1
        } else {
            memory.privateStackLoads += 1
        }
    }

    private static func classifyStore(_ rhs: String, memory: inout AIRMemoryCounts) {
        if rhs.contains("addrspace(1)*") {
            memory.deviceStores += 1
            memory.estimatedDeviceBytes += estimateElementBytes(fromLoadOrStore: rhs)
        } else if rhs.contains("addrspace(3)*") {
            memory.threadgroupStores += 1
        } else {
            memory.privateStackStores += 1
        }
    }

    private static func classifyCall(
        _ rhs: String,
        instructions: inout AIRInstructionCounts,
        memory: inout AIRMemoryCounts
    ) {
        if rhs.contains("@air.wg.barrier") {
            instructions.threadgroupBarriers += 1
        } else if rhs.contains("@air.simdgroup.barrier") {
            instructions.simdgroupBarriers += 1
        } else if rhs.contains("@air.fma.") {
            let w = vectorWidth(in: rhs)
            if rhs.contains("bf16") || rhs.contains("bfloat") {
                instructions.bf16FMA += w
            } else if rhs.contains("f16") || rhs.contains("half") {
                instructions.fp16FMA += w
            } else {
                instructions.fp32FMA += w
            }
        } else if rhs.contains("@air.simdgroup_matrix_8x8_multiply_accumulate") {
            instructions.simdgroupMMA += 1
        } else if rhs.contains("@air.simdgroup_matrix_8x8_load") {
            let bytesPerElem = rhs.contains("f32") ? 4 : 2
            if rhs.contains(".p3") || rhs.contains("addrspace(3)") {
                memory.simdgroupMatrixTGLoads += 1
            } else {
                memory.simdgroupMatrixDeviceLoads += 1
                // 64 elements across 32 lanes = 2 elements/thread
                memory.estimatedDeviceBytes += 2 * bytesPerElem
            }
        } else if rhs.contains("@air.simdgroup_matrix_8x8_store") {
            let bytesPerElem = rhs.contains("f32") ? 4 : 2
            if rhs.contains(".p3") || rhs.contains("addrspace(3)") {
                memory.simdgroupMatrixTGStores += 1
            } else {
                memory.simdgroupMatrixDeviceStores += 1
                memory.estimatedDeviceBytes += 2 * bytesPerElem
            }
        } else if rhs.contains("@air.atomic.") {
            instructions.atomics += 1
        } else if rhs.contains("@air.convert.") {
            instructions.conversions += 1
        } else if isSpecialFunction(rhs) {
            instructions.specialFunctions += vectorWidth(in: rhs)
        }
    }

    private static func isSpecialFunction(_ rhs: String) -> Bool {
        let sfuTokens = [
            "@air.fast_exp", "@air.exp",
            "@air.fast_log", "@air.log",
            "@air.fast_rsqrt", "@air.rsqrt",
            "@air.fast_sqrt", "@air.sqrt",
            "@air.fast_sin", "@air.sin",
            "@air.fast_cos", "@air.cos",
            "@air.fast_tan", "@air.tan",
            "@air.fast_pow", "@air.pow",
            "@air.fast_tanh", "@air.tanh",
            "@air.fast_recip", "@air.recip",
            "@air.fast_divide", "@air.divide",
        ]
        return sfuTokens.contains { rhs.contains($0) }
    }

    private static func vectorWidth(in irLine: String) -> Int {
        guard let open = irLine.firstIndex(of: "<"),
              let xRange = irLine[open...].range(of: " x ")
        else {
            return 1
        }
        let countStr = irLine[irLine.index(after: open)..<xRange.lowerBound].trimmingCharacters(in: .whitespaces)
        return Int(countStr) ?? 1
    }

    private static func estimateElementBytes(fromLoadOrStore rhs: String) -> Int {
        let width = vectorWidth(in: rhs)
        let scalarBytes: Int
        if rhs.contains("double") || rhs.contains("i64") {
            scalarBytes = 8
        } else if rhs.contains("float") || rhs.contains("i32") {
            scalarBytes = 4
        } else if rhs.contains("half") || rhs.contains("bfloat") || rhs.contains("i16") {
            scalarBytes = 2
        } else if rhs.contains("i8") || rhs.contains("i1") {
            scalarBytes = 1
        } else {
            scalarBytes = 4
        }
        return width * scalarBytes
    }

    private static func estimateTypeBytes(_ typeText: String) -> Int {
        // Supports arrays like "[256 x float]" or "[32 x <4 x float>]" or scalar types
        let trimmed = typeText.trimmingCharacters(in: .whitespaces)
        if trimmed.hasPrefix("["),
           let xRange = trimmed.range(of: " x "),
           let close = trimmed.lastIndex(of: "]") {
            let countStr = trimmed[trimmed.index(after: trimmed.startIndex)..<xRange.lowerBound].trimmingCharacters(in: .whitespaces)
            let count = Int(countStr) ?? 1
            let inner = String(trimmed[xRange.upperBound..<close])
            return count * estimateTypeBytes(inner)
        }
        return estimateElementBytes(fromLoadOrStore: trimmed)
    }

    private static func runXcrun(arguments: [String]) throws -> String {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/xcrun")
        process.arguments = arguments

        let stdoutPipe = Pipe()
        let stderrPipe = Pipe()
        process.standardOutput = stdoutPipe
        process.standardError = stderrPipe

        try process.run()
        let stdoutData = stdoutPipe.fileHandleForReading.readDataToEndOfFile()
        let stderrData = stderrPipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()

        let stdout = String(decoding: stdoutData, as: UTF8.self)
        let stderr = String(decoding: stderrData, as: UTF8.self)

        guard process.terminationStatus == 0 else {
            throw AgxError.toolchainError(
                command: "xcrun " + arguments.joined(separator: " "),
                exitCode: process.terminationStatus,
                stderr: stderr.trimmingCharacters(in: .whitespacesAndNewlines)
            )
        }
        return stdout
    }
}
