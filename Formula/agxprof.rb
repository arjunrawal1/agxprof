class Agxprof < Formula
  desc "CLI roofline profiler, LLVM AIR analyzer, and occupancy debugger for Apple Silicon Metal compute kernels"
  homepage "https://github.com/arjunrawal1/agxprof"
  url "https://github.com/arjunrawal1/agxprof/releases/download/v0.1.0/agxprof-0.1.0-arm64-apple-macosx.tar.gz"
  version "0.1.0"
  sha256 "def42e51fc569c5df22d237f987ee766a3afba2f834c0e66e90b0ba99526ddb8"
  license "MIT"

  head do
    url "https://github.com/arjunrawal1/agxprof.git", branch: "main"
    depends_on xcode: ["15.3", :build]
  end

  depends_on :macos
  depends_on arch: :arm64

  def install
    if build.head?
      system "swift", "build", "-c", "release", "--disable-sandbox"
      bin.install ".build/release/agxprof"
    else
      bin.install "agxprof"
    end
  end

  test do
    assert_match version.to_s, shell_output("#{bin}/agxprof --version")
  end
end
