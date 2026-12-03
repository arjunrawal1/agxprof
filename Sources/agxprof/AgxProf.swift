import AgxCore
import ArgumentParser

@main
struct AgxProf: ParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "agxprof",
        abstract: "Roofline profiler, LLVM AIR analyzer, and occupancy debugger for Apple Silicon Metal compute kernels.",
        version: AgxCore.version,
        subcommands: [
            BenchCommand.self,
            InspectCommand.self,
            ProfileCommand.self,
            DiffCommand.self,
        ]
    )
}
