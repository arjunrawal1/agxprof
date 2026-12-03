// swift-tools-version: 5.10

import PackageDescription

let package = Package(
    name: "agxprof",
    platforms: [
        .macOS(.v14),
    ],
    products: [
        .executable(name: "agxprof", targets: ["agxprof"]),
        .library(name: "AgxCore", targets: ["AgxCore"]),
    ],
    dependencies: [
        .package(url: "https://github.com/apple/swift-argument-parser.git", from: "1.5.0"),
    ],
    targets: [
        .target(
            name: "AgxCore",
            linkerSettings: [
                .linkedFramework("Metal"),
                .linkedFramework("IOKit"),
            ]
        ),
        .executableTarget(
            name: "agxprof",
            dependencies: [
                "AgxCore",
                .product(name: "ArgumentParser", package: "swift-argument-parser"),
            ]
        ),
        .testTarget(
            name: "AgxCoreTests",
            dependencies: ["AgxCore"]
        ),
    ]
)
