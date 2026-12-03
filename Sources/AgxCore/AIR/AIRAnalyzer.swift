import Foundation

public struct AIRInstructionCounts: Codable, Sendable, Equatable {
    public var fpAddSubMul: Int = 0
    public var fpFMA: Int = 0
    public var fpDivRem: Int = 0
    public var specialFunctions: Int = 0
    public var simdgroupMMA: Int = 0
    public var integerOps: Int = 0
    public var conversions: Int = 0
    public var threadgroupBarriers: Int = 0
    public var simdgroupBarriers: Int = 0
    public var atomics: Int = 0

    public init() {}

    /// Estimated static FLOPs per thread across the function body (non-loop-expanded).
    public var estimatedStaticFLOPs: Double {
        let scalarFP = Double(fpAddSubMul + fpDivRem + specialFunctions)
        let fmaFLOPs = Double(fpFMA) * 2.0
        // Each 8x8x8 simdgroup_matrix_multiply_accumulate performs 1024 FLOPs across 32 lanes (32 FLOPs/thread).
        let mmaFLOPs = Double(simdgroupMMA) * 32.0
        return scalarFP + fmaFLOPs + mmaFLOPs
    }
}

public struct AIRMemoryCounts: Codable, Sendable, Equatable {
    public var deviceLoads: Int = 0
    public var deviceStores: Int = 0
    public var constantLoads: Int = 0
    public var threadgroupLoads: Int = 0
    public var threadgroupStores: Int = 0
    public var privateStackAllocas: Int = 0
    public var privateStackLoads: Int = 0
    public var privateStackStores: Int = 0
    public var simdgroupMatrixLoads: Int = 0
    public var simdgroupMatrixStores: Int = 0
    public var estimatedDeviceBytes: Int = 0

    public init() {}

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

    public init(
        name: String,
        targetTriple: String?,
        instructions: AIRInstructionCounts,
        memory: AIRMemoryCounts,
        totalIRInstructions: Int
    ) {
        self.name = name
        self.targetTriple = targetTriple
        self.instructions = instructions
        self.memory = memory
        self.totalIRInstructions = totalIRInstructions
    }

    public var staticArithmeticIntensity: Double {
        guard memory.estimatedDeviceBytes > 0 else { return 0 }
        return instructions.estimatedStaticFLOPs / Double(memory.estimatedDeviceBytes)
    }
}

public enum AIRAnalyzer {
    /// Emits textual LLVM AIR IR for `.metal`, `.air`, or `.metallib` using Apple's built-in `xcrun` Metal toolchain.
    public static func emitTextualIR(
        inputPath: String,
        extraCompilerFlags: [String] = []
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

    /// Parses textual LLVM AIR IR and returns per-function static analysis results.
    public static func parse(textualIR: String, functionFilter: String? = nil) -> [AIRKernelAnalysis] {
        let lines = textualIR.split(omittingEmptySubsequences: false, whereSeparator: \.isNewline).map(String.init)
        var targetTriple: String?

        for line in lines {
            if line.hasPrefix("target triple = \"") {
                targetTriple = line
                    .replacingOccurrences(of: "target triple = \"", with: "")
                    .trimmingCharacters(in: CharacterSet(charactersIn: "\" "))
                break
            }
        }

        var results: [AIRKernelAnalysis] = []
        var currentName: String?
        var inst = AIRInstructionCounts()
        var mem = AIRMemoryCounts()
        var totalInstructions = 0

        for rawLine in lines {
            let line = rawLine.trimmingCharacters(in: .whitespaces)

            if line.hasPrefix("define ") {
                if let name = extractFunctionName(fromDefineLine: line) {
                    if functionFilter == nil || functionFilter == name {
                        currentName = name
                        inst = AIRInstructionCounts()
                        mem = AIRMemoryCounts()
                        totalInstructions = 0
                    } else {
                        currentName = nil
                    }
                }
                continue
            }

            guard let activeName = currentName else { continue }

            if line == "}" {
                results.append(
                    AIRKernelAnalysis(
                        name: activeName,
                        targetTriple: targetTriple,
                        instructions: inst,
                        memory: mem,
                        totalIRInstructions: totalInstructions
                    )
                )
                currentName = nil
                continue
            }

            if line.isEmpty || line.hasPrefix(";") || line.hasSuffix(":") {
                continue
            }

            totalInstructions += 1
            classifyInstruction(line, instructions: &inst, memory: &mem)
        }

        return results
    }

    private static func extractFunctionName(fromDefineLine line: String) -> String? {
        guard let atIdx = line.firstIndex(of: "@") else { return nil }
        let afterAt = line[line.index(after: atIdx)...]
        guard let parenIdx = afterAt.firstIndex(of: "(") else { return nil }
        return String(afterAt[..<parenIdx]).trimmingCharacters(in: CharacterSet(charactersIn: "\""))
    }

    private static func classifyInstruction(
        _ line: String,
        instructions: inout AIRInstructionCounts,
        memory: inout AIRMemoryCounts
    ) {
        let rhs: String
        if let eqRange = line.range(of: " = ") {
            rhs = String(line[eqRange.upperBound...])
        } else {
            rhs = line
        }

        if rhs.hasPrefix("alloca ") {
            memory.privateStackAllocas += 1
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
            instructions.fpAddSubMul += vectorWidth(in: rhs)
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
            instructions.fpFMA += vectorWidth(in: rhs)
        } else if rhs.contains("@air.simdgroup_matrix_8x8_multiply_accumulate") {
            instructions.simdgroupMMA += 1
        } else if rhs.contains("@air.simdgroup_matrix_8x8_load") {
            memory.simdgroupMatrixLoads += 1
            // 64 elements across 32 lanes = 2 elements/thread; half/bfloat = 2B, float = 4B
            let bytesPerElem = rhs.contains("f32") ? 4 : 2
            memory.estimatedDeviceBytes += 2 * bytesPerElem
        } else if rhs.contains("@air.simdgroup_matrix_8x8_store") {
            memory.simdgroupMatrixStores += 1
            let bytesPerElem = rhs.contains("f32") ? 4 : 2
            memory.estimatedDeviceBytes += 2 * bytesPerElem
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
