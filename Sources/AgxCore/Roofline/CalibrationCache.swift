import Foundation

public enum CalibrationCache {
    public static func defaultCacheDirectory() -> URL {
        let home = FileManager.default.homeDirectoryForCurrentUser
        return home.appendingPathComponent(".cache/agxprof", isDirectory: true)
    }

    public static func cacheURL(for device: GPUDeviceInfo, directory: URL? = nil) -> URL {
        let dir = directory ?? defaultCacheDirectory()
        let arch = sanitize(device.architectureName)
        let cores = device.gpuCoreCount.map { "\($0)c" } ?? "unknownc"
        return dir.appendingPathComponent("ceilings-\(arch)-\(cores).json")
    }

    public static func load(for device: GPUDeviceInfo, directory: URL? = nil) -> RooflineCeilings? {
        let url = cacheURL(for: device, directory: directory)
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        guard let data = try? Data(contentsOf: url) else { return nil }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return try? decoder.decode(RooflineCeilings.self, from: data)
    }

    public static func save(_ ceilings: RooflineCeilings, for device: GPUDeviceInfo, directory: URL? = nil) throws -> URL {
        let url = cacheURL(for: device, directory: directory)
        try FileManager.default.createDirectory(
            at: url.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        let data = try encoder.encode(ceilings)
        try data.write(to: url, options: .atomic)
        return url
    }

    private static func sanitize(_ raw: String) -> String {
        let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "-_"))
        return raw.unicodeScalars.map { allowed.contains($0) ? Character($0) : "_" }.map(String.init).joined()
    }
}
