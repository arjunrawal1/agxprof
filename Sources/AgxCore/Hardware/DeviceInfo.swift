import Foundation
import IOKit
import Metal

public struct GPUDeviceInfo: Codable, Sendable, Equatable {
    public let name: String
    public let architectureName: String
    public let metalPluginName: String?
    public let gpuCoreCount: Int?
    public let hasUnifiedMemory: Bool
    public let recommendedMaxWorkingSetSize: UInt64
    public let maxBufferLength: UInt64
    public let maxThreadgroupMemoryLength: Int
    public let maxThreadsPerThreadgroupWidth: Int
    public let maxThreadsPerThreadgroupHeight: Int
    public let maxThreadsPerThreadgroupDepth: Int
    public let supportedFamilies: [String]
    public let counterSets: [String]
    public let supportsStageBoundaryCounters: Bool
    public let supportsDispatchBoundaryCounters: Bool

    public init(
        name: String,
        architectureName: String,
        metalPluginName: String?,
        gpuCoreCount: Int?,
        hasUnifiedMemory: Bool,
        recommendedMaxWorkingSetSize: UInt64,
        maxBufferLength: UInt64,
        maxThreadgroupMemoryLength: Int,
        maxThreadsPerThreadgroupWidth: Int,
        maxThreadsPerThreadgroupHeight: Int,
        maxThreadsPerThreadgroupDepth: Int,
        supportedFamilies: [String],
        counterSets: [String],
        supportsStageBoundaryCounters: Bool,
        supportsDispatchBoundaryCounters: Bool
    ) {
        self.name = name
        self.architectureName = architectureName
        self.metalPluginName = metalPluginName
        self.gpuCoreCount = gpuCoreCount
        self.hasUnifiedMemory = hasUnifiedMemory
        self.recommendedMaxWorkingSetSize = recommendedMaxWorkingSetSize
        self.maxBufferLength = maxBufferLength
        self.maxThreadgroupMemoryLength = maxThreadgroupMemoryLength
        self.maxThreadsPerThreadgroupWidth = maxThreadsPerThreadgroupWidth
        self.maxThreadsPerThreadgroupHeight = maxThreadsPerThreadgroupHeight
        self.maxThreadsPerThreadgroupDepth = maxThreadsPerThreadgroupDepth
        self.supportedFamilies = supportedFamilies
        self.counterSets = counterSets
        self.supportsStageBoundaryCounters = supportsStageBoundaryCounters
        self.supportsDispatchBoundaryCounters = supportsDispatchBoundaryCounters
    }

    public static func detectDefault() throws -> GPUDeviceInfo {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw AgxError.noMetalDevice
        }
        return detect(from: device)
    }

    public static func detect(from device: MTLDevice) -> GPUDeviceInfo {
        let iokit = queryIOKitAccelerator()
        let families: [(String, MTLGPUFamily)] = [
            ("apple7", .apple7),
            ("apple8", .apple8),
            ("apple9", .apple9),
            ("metal3", .metal3),
            ("mac2", .mac2),
            ("common3", .common3),
        ]
        let supported = families.compactMap { name, family in
            device.supportsFamily(family) ? name : nil
        }
        let sets = (device.counterSets ?? []).map(\.name)
        let maxTG = device.maxThreadsPerThreadgroup

        return GPUDeviceInfo(
            name: device.name,
            architectureName: device.architecture.name,
            metalPluginName: iokit.metalPluginName,
            gpuCoreCount: iokit.coreCount,
            hasUnifiedMemory: device.hasUnifiedMemory,
            recommendedMaxWorkingSetSize: device.recommendedMaxWorkingSetSize,
            maxBufferLength: UInt64(device.maxBufferLength),
            maxThreadgroupMemoryLength: device.maxThreadgroupMemoryLength,
            maxThreadsPerThreadgroupWidth: maxTG.width,
            maxThreadsPerThreadgroupHeight: maxTG.height,
            maxThreadsPerThreadgroupDepth: maxTG.depth,
            supportedFamilies: supported,
            counterSets: sets,
            supportsStageBoundaryCounters: device.supportsCounterSampling(.atStageBoundary),
            supportsDispatchBoundaryCounters: device.supportsCounterSampling(.atDispatchBoundary)
        )
    }

    private struct IOKitAcceleratorInfo {
        let coreCount: Int?
        let metalPluginName: String?
    }

    private static func queryIOKitAccelerator() -> IOKitAcceleratorInfo {
        guard let matching = IOServiceMatching("AGXAccelerator") else {
            return IOKitAcceleratorInfo(coreCount: nil, metalPluginName: nil)
        }
        var iterator: io_iterator_t = 0
        guard IOServiceGetMatchingServices(kIOMainPortDefault, matching, &iterator) == KERN_SUCCESS else {
            return IOKitAcceleratorInfo(coreCount: nil, metalPluginName: nil)
        }
        defer { IOObjectRelease(iterator) }

        var service = IOIteratorNext(iterator)
        while service != 0 {
            defer {
                IOObjectRelease(service)
                service = IOIteratorNext(iterator)
            }
            let cores = IORegistryEntryCreateCFProperty(
                service,
                "gpu-core-count" as CFString,
                kCFAllocatorDefault,
                0
            )?.takeRetainedValue() as? NSNumber

            let plugin = IORegistryEntryCreateCFProperty(
                service,
                "MetalPluginName" as CFString,
                kCFAllocatorDefault,
                0
            )?.takeRetainedValue() as? String

            if cores != nil || plugin != nil {
                return IOKitAcceleratorInfo(
                    coreCount: cores?.intValue,
                    metalPluginName: plugin
                )
            }
        }
        return IOKitAcceleratorInfo(coreCount: nil, metalPluginName: nil)
    }
}
