import Foundation

public enum AgxCore {
    public static let version = "0.1.0-dev"
}

public enum AgxError: Error, LocalizedError, Sendable {
    case noMetalDevice
    case commandQueueUnavailable
    case compilationFailed(String)
    case functionNotFound(String)
    case toolchainError(command: String, exitCode: Int32, stderr: String)
    case unsupportedInputFormat(String)
    case invalidConfiguration(String)

    public var errorDescription: String? {
        switch self {
        case .noMetalDevice:
            return "No compatible Apple Silicon Metal GPU device found."
        case .commandQueueUnavailable:
            return "Failed to create a Metal command queue."
        case .compilationFailed(let message):
            return "Metal shader compilation failed: \(message)"
        case .functionNotFound(let name):
            return "Kernel function '\(name)' was not found in the compiled library."
        case .toolchainError(let command, let exitCode, let stderr):
            return "Toolchain command '\(command)' failed (exit \(exitCode)): \(stderr)"
        case .unsupportedInputFormat(let path):
            return "Unsupported input file format: \(path). Expected .metal, .air, or .metallib."
        case .invalidConfiguration(let detail):
            return "Invalid configuration: \(detail)"
        }
    }
}
