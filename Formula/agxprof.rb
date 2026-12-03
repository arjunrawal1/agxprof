class Agxprof < Formula
  desc "CLI roofline profiler, LLVM AIR analyzer, and occupancy debugger for Apple Silicon Metal compute kernels"
  homepage "https://github.com/arjunrawal1/agxprof"
  url "https://github.com/arjunrawal1/agxprof/archive/refs/tags/v0.1.0.tar.gz"
  sha256 "REPLACE_WITH_V0_1_0_RELEASE_TARBALL_SHA256"
  license "MIT"
  head "https://github.com/arjunrawal1/agxprof.git", branch: "main"

  depends_on :macos
  depends_on arch: :arm64
  depends_on xcode: ["15.3", :build]

  def install
    system "swift", "build", "-c", "release", "--disable-sandbox"
    bin.install ".build/release/agxprof"
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/agxprof --version")
  end
end
