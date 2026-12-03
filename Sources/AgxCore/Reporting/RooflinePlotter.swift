import Foundation

public enum RooflinePlotter {
    /// Renders a clean log-log ASCII roofline chart for terminal output.
    public static func renderASCII(
        ceilings: RooflineCeilings,
        assessment: RooflineAssessment,
        kernelName: String,
        width: Int = 62,
        height: Int = 13
    ) -> String {
        let precision = assessment.precision
        let peakTFLOPs = max(0.1, ceilings.peakTFLOPs(for: precision))
        let peakDRAM = max(1.0, ceilings.peakDRAMGBs)
        let slcBW = ceilings.slcBandwidthGBs
        let ridge = ceilings.ridgePoint(for: precision)

        // Log10 bounds covering 0.0625 .. 1024 FLOP/B and 0.05 .. ~1.4x peak TFLOP/s
        let minLogX = log10(0.0625)
        let maxLogX = log10(max(256.0, ridge * 8.0))
        let maxY = peakTFLOPs * 1.25
        let minY = max(0.01, peakTFLOPs / 200.0)
        let minLogY = log10(minY)
        let maxLogY = log10(maxY)

        var grid = Array(repeating: Array(repeating: Character(" "), count: width), count: height)

        func xToCol(_ ai: Double) -> Int {
            let clamped = max(pow(10, minLogX), min(pow(10, maxLogX), ai))
            let t = (log10(clamped) - minLogX) / (maxLogX - minLogX)
            return max(0, min(width - 1, Int(round(t * Double(width - 1)))))
        }

        func yToRow(_ tf: Double) -> Int {
            let clamped = max(minY, min(maxY, tf))
            let t = (log10(clamped) - minLogY) / (maxLogY - minLogY)
            return max(0, min(height - 1, height - 1 - Int(round(t * Double(height - 1)))))
        }

        // Draw SLC dashed roof (if measured and above DRAM)
        if let slc = slcBW, slc > peakDRAM * 1.15 {
            for col in 0..<width {
                let logX = minLogX + (Double(col) / Double(width - 1)) * (maxLogX - minLogX)
                let ai = pow(10, logX)
                let slcRoof = (slc * ai) / 1000.0
                if slcRoof < peakTFLOPs * 0.99 && slcRoof >= minY {
                    let r = yToRow(slcRoof)
                    if col % 2 == 0 {
                        grid[r][col] = "·"
                    }
                }
            }
        }

        // Draw primary DRAM slope + compute plateau
        for col in 0..<width {
            let logX = minLogX + (Double(col) / Double(width - 1)) * (maxLogX - minLogX)
            let ai = pow(10, logX)
            let dramRoof = (peakDRAM * ai) / 1000.0
            let yVal = min(peakTFLOPs, dramRoof)
            guard yVal >= minY else { continue }
            let r = yToRow(yVal)
            if dramRoof >= peakTFLOPs * 0.98 {
                grid[r][col] = "═"
            } else {
                grid[r][col] = "╱"
            }
        }

        // Mark ridge point
        let ridgeCol = xToCol(ridge)
        let ridgeRow = yToRow(peakTFLOPs)
        grid[ridgeRow][ridgeCol] = "┼"

        // Mark kernel point ★
        let kAI = max(pow(10, minLogX), assessment.arithmeticIntensity)
        let kTF = max(minY, assessment.achievedTFLOPs)
        let kCol = xToCol(kAI)
        let kRow = yToRow(kTF)
        grid[kRow][kCol] = "★"

        var out: [String] = []
        out.append("Roofline (\(ceilings.deviceName) — \(precision.displayName), ridge = \(String(format: "%.1f", ridge)) FLOP/B):")

        for r in 0..<height {
            let t = Double(height - 1 - r) / Double(height - 1)
            let yVal = pow(10, minLogY + t * (maxLogY - minLogY))
            let yLabel: String
            if r == yToRow(peakTFLOPs) {
                yLabel = String(format: "%5.1fT", peakTFLOPs)
            } else if r == 0 || r == height / 2 || r == height - 1 {
                yLabel = formatTFLOPsAxis(yVal)
            } else {
                yLabel = "      "
            }
            let rowStr = String(grid[r])
            let suffix: String
            if r == kRow {
                suffix = "  ★ \(kernelName) (\(assessment.bottleneck.rawValue))"
            } else if r == ridgeRow && ridgeRow != kRow {
                suffix = "  ← \(precision.displayName) ceiling (\(String(format: "%.1f", peakTFLOPs)) TFLOP/s)"
            } else {
                suffix = ""
            }
            out.append("  \(yLabel) ┤\(rowStr)\(suffix)")
        }

        out.append("         └" + String(repeating: "─", count: width) + "→ AI (FLOP/B)")

        // X-axis tick labels
        let ticks: [Double] = [0.1, 1.0, 10.0, 100.0]
        var tickLine = Array(repeating: Character(" "), count: width + 10)
        for tick in ticks where log10(tick) >= minLogX && log10(tick) <= maxLogX {
            let c = xToCol(tick) + 10
            let lbl = tick < 1 ? String(format: "%.1f", tick) : String(format: "%.0f", tick)
            for (idx, ch) in lbl.enumerated() where c + idx < tickLine.count {
                tickLine[c + idx] = ch
            }
        }
        out.append(String(tickLine).replacingOccurrences(of: "\\s+$", with: "", options: .regularExpression))
        let slcLegend = slcBW.map { String(format: "  · SLC %.0f GB/s", $0) } ?? ""
        out.append(String(format: "  Legend: ╱ DRAM %.0f GB/s%@  ═ %@ %.1f TFLOP/s  ★ Kernel", peakDRAM, slcLegend, precision.displayName, peakTFLOPs))
        return out.joined(separator: "\n")
    }

    /// Renders a clean, self-contained publication-grade log-log SVG roofline chart.
    public static func renderSVG(report: ProfileReport) -> String {
        let W: Double = 880
        let H: Double = 520
        let padL: Double = 88
        let padR: Double = 44
        let padT: Double = 78
        let padB: Double = 86
        let plotW = W - padL - padR
        let plotH = H - padT - padB

        let ceilings = report.ceilings
        let assessment = report.roofline
        let precision = assessment.precision
        let peakDRAM = max(1.0, ceilings.peakDRAMGBs)
        let peakComp = max(0.1, ceilings.peakTFLOPs(for: precision))
        let ridge = ceilings.ridgePoint(for: precision)

        let minAI: Double = 0.05
        let maxAI: Double = max(512.0, ridge * 10.0)
        let minLogX = log10(minAI)
        let maxLogX = log10(maxAI)

        let minTF: Double = 0.01
        let maxTF: Double = max(peakComp * 1.45, ceilings.fp16TFLOPs * 1.25)
        let minLogY = log10(minTF)
        let maxLogY = log10(maxTF)

        func sx(_ ai: Double) -> Double {
            let v = max(minAI, min(maxAI, ai))
            return padL + ((log10(v) - minLogX) / (maxLogX - minLogX)) * plotW
        }

        func sy(_ tf: Double) -> Double {
            let v = max(minTF, min(maxTF, tf))
            return padT + plotH - ((log10(v) - minLogY) / (maxLogY - minLogY)) * plotH
        }

        func fmt(_ v: Double) -> String { String(format: "%.1f", v) }

        // Build primary roofline polyline points
        let startAI = max(minAI, (minTF * 1000.0) / peakDRAM)
        let p0 = (sx(startAI), sy((peakDRAM * startAI) / 1000.0))
        let pRidge = (sx(ridge), sy(peakComp))
        let pEnd = (sx(maxAI), sy(peakComp))

        // Optional SLC dashed line
        var slcPathSVG = ""
        if let slc = ceilings.slcBandwidthGBs, slc > peakDRAM * 1.15 {
            let slcStartAI = max(minAI, (minTF * 1000.0) / slc)
            let slcRidge = (peakComp * 1000.0) / slc
            let s0 = (sx(slcStartAI), sy((slc * slcStartAI) / 1000.0))
            let s1 = (sx(slcRidge), sy(peakComp))
            slcPathSVG = """
              <line x1="\(fmt(s0.0))" y1="\(fmt(s0.1))" x2="\(fmt(s1.0))" y2="\(fmt(s1.1))" stroke="#38bdf8" stroke-width="2" stroke-dasharray="6,5" opacity="0.85"/>
              <text x="\(fmt((s0.0 + s1.0) * 0.5 - 32))" y="\(fmt((s0.1 + s1.1) * 0.5 - 10))" fill="#38bdf8" font-size="11" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">SLC \(String(format: "%.0f", slc)) GB/s</text>
            """
        }

        // Secondary FP32/FP16 reference ceiling if different from active precision
        var secondaryCeilingSVG = ""
        if precision != .fp16 && ceilings.fp16TFLOPs > peakComp * 1.05 {
            let y16 = sy(ceilings.fp16TFLOPs)
            let r16 = ceilings.ridgePoint(for: .fp16)
            secondaryCeilingSVG = """
              <line x1="\(fmt(sx(r16)))" y1="\(fmt(y16))" x2="\(fmt(sx(maxAI)))" y2="\(fmt(y16))" stroke="#a78bfa" stroke-width="1.5" stroke-dasharray="4,4" opacity="0.7"/>
              <text x="\(fmt(sx(maxAI) - 6))" y="\(fmt(y16 - 6))" text-anchor="end" fill="#a78bfa" font-size="11" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">FP16 Peak \(String(format: "%.1f", ceilings.fp16TFLOPs)) TFLOP/s</text>
            """
        }

        // Gridlines (powers of 10)
        var gridSVG = ""
        for exp in -1...3 {
            let ai = pow(10.0, Double(exp))
            guard ai >= minAI && ai <= maxAI else { continue }
            let x = sx(ai)
            let lbl = ai < 1 ? String(format: "%.1f", ai) : String(format: "%.0f", ai)
            gridSVG += """
              <line x1="\(fmt(x))" y1="\(fmt(padT))" x2="\(fmt(x))" y2="\(fmt(padT + plotH))" stroke="#1e293b" stroke-width="1"/>
              <text x="\(fmt(x))" y="\(fmt(padT + plotH + 20))" text-anchor="middle" fill="#94a3b8" font-size="11" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">\(lbl)</text>
            """
        }
        for exp in -2...2 {
            let tf = pow(10.0, Double(exp))
            guard tf >= minTF && tf <= maxTF else { continue }
            let y = sy(tf)
            let lbl = tf < 1 ? String(format: "%.2g", tf) : String(format: "%.0f", tf)
            gridSVG += """
              <line x1="\(fmt(padL))" y1="\(fmt(y))" x2="\(fmt(padL + plotW))" y2="\(fmt(y))" stroke="#1e293b" stroke-width="1"/>
              <text x="\(fmt(padL - 10))" y="\(fmt(y + 4))" text-anchor="end" fill="#94a3b8" font-size="11" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">\(lbl)</text>
            """
        }

        // Kernel marker
        let kx = sx(max(minAI, assessment.arithmeticIntensity))
        let ky = sy(max(minTF, assessment.achievedTFLOPs))
        let cardX = kx + 18 + 230 > W - padR ? kx - 248 : kx + 18
        let cardY = max(padT + 8, min(padT + plotH - 86, ky - 36))

        let coreLabel = ceilings.gpuCoreCount.map { "\($0)-core" } ?? ""
        let headerSub = escapeXML("\(ceilings.deviceName) \(coreLabel) | DRAM \(String(format: "%.0f", peakDRAM)) GB/s | \(precision.displayName) \(String(format: "%.1f", peakComp)) TFLOP/s | Ridge \(String(format: "%.1f", ridge)) FLOP/B")
        let kernelEsc = escapeXML(report.kernelName)

        return """
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 \(Int(W)) \(Int(H))" width="\(Int(W))" height="\(Int(H))">
          <defs>
            <linearGradient id="bg" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="#0b1120"/>
              <stop offset="100%" stop-color="#0f172a"/>
            </linearGradient>
          </defs>
          <rect width="100%" height="100%" rx="12" fill="url(#bg)"/>
          <text x="\(fmt(padL))" y="34" fill="#f8fafc" font-size="18" font-weight="700" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, sans-serif">agxprof Roofline — \(kernelEsc)</text>
          <text x="\(fmt(padL))" y="56" fill="#94a3b8" font-size="12" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">\(headerSub)</text>

          <!-- Gridlines -->
        \(gridSVG)

          <!-- Axes -->
          <rect x="\(fmt(padL))" y="\(fmt(padT))" width="\(fmt(plotW))" height="\(fmt(plotH))" fill="none" stroke="#334155" stroke-width="1.5"/>

          <!-- Roofline curves -->
        \(slcPathSVG)
        \(secondaryCeilingSVG)
          <polyline points="\(fmt(p0.0)),\(fmt(p0.1)) \(fmt(pRidge.0)),\(fmt(pRidge.1)) \(fmt(pEnd.0)),\(fmt(pEnd.1))" fill="none" stroke="#22d3ee" stroke-width="3" stroke-linejoin="round"/>

          <!-- Ridge vertical guide -->
          <line x1="\(fmt(pRidge.0))" y1="\(fmt(pRidge.1))" x2="\(fmt(pRidge.0))" y2="\(fmt(padT + plotH))" stroke="#475569" stroke-width="1" stroke-dasharray="3,4"/>
          <circle cx="\(fmt(pRidge.0))" cy="\(fmt(pRidge.1))" r="4" fill="#22d3ee"/>
          <text x="\(fmt(pRidge.0 + 8))" y="\(fmt(pRidge.1 - 10))" fill="#67e8f9" font-size="11" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">Ridge \(String(format: "%.1f", ridge)) FLOP/B</text>
          <text x="\(fmt(pEnd.0 - 6))" y="\(fmt(pEnd.1 - 8))" text-anchor="end" fill="#22d3ee" font-size="11" font-weight="600" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">\(precision.displayName) \(String(format: "%.1f", peakComp)) TFLOP/s</text>

          <!-- Kernel Point -->
          <line x1="\(fmt(kx))" y1="\(fmt(ky))" x2="\(fmt(kx))" y2="\(fmt(padT + plotH))" stroke="#f59e0b" stroke-width="1" stroke-dasharray="3,3" opacity="0.7"/>
          <circle cx="\(fmt(kx))" cy="\(fmt(ky))" r="9" fill="#f59e0b" opacity="0.22"/>
          <circle cx="\(fmt(kx))" cy="\(fmt(ky))" r="5" fill="#f59e0b" stroke="#fef3c7" stroke-width="1.5"/>

          <!-- Callout Card -->
          <rect x="\(fmt(cardX))" y="\(fmt(cardY))" width="232" height="78" rx="8" fill="#1e293b" stroke="#f59e0b" stroke-width="1.2" opacity="0.95"/>
          <text x="\(fmt(cardX + 12))" y="\(fmt(cardY + 20))" fill="#fef3c7" font-size="12" font-weight="700" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">\(kernelEsc)</text>
          <text x="\(fmt(cardX + 12))" y="\(fmt(cardY + 38))" fill="#fbbf24" font-size="11" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">\(assessment.bottleneck.rawValue) (AI \(String(format: "%.2f", assessment.arithmeticIntensity)))</text>
          <text x="\(fmt(cardX + 12))" y="\(fmt(cardY + 54))" fill="#e2e8f0" font-size="11" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">\(String(format: "%.1f", assessment.achievedBandwidthGBs)) GB/s | \(String(format: "%.2f", assessment.achievedTFLOPs)) TFLOP/s</text>
          <text x="\(fmt(cardX + 12))" y="\(fmt(cardY + 70))" fill="#94a3b8" font-size="10" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">Median \(String(format: "%.3f", report.timing.medianMs)) ms | TG \(report.threadgroupSize.label)</text>

          <!-- Axis titles -->
          <text x="\(fmt(padL + plotW / 2))" y="\(fmt(H - 28))" text-anchor="middle" fill="#cbd5e1" font-size="13" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, sans-serif">Arithmetic Intensity (FLOP / Byte)</text>
          <text x="26" y="\(fmt(padT + plotH / 2))" text-anchor="middle" fill="#cbd5e1" font-size="13" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, sans-serif" transform="rotate(-90 26 \(fmt(padT + plotH / 2)))">Performance (TFLOP/s)</text>
        </svg>
        """
    }

    private static func formatTFLOPsAxis(_ val: Double) -> String {
        if val >= 10 {
            return String(format: "%5.1fT", val)
        } else if val >= 1 {
            return String(format: "%5.2fT", val)
        }
        return String(format: "%5.0fG", val * 1000.0)
    }

    public struct MultiKernelPlotPoint: Sendable {
        public let label: String
        public let arithmeticIntensity: Double
        public let achievedTFLOPs: Double
        public let bottleneck: String
        public let colorHex: String

        public init(label: String, arithmeticIntensity: Double, achievedTFLOPs: Double, bottleneck: String, colorHex: String) {
            self.label = label
            self.arithmeticIntensity = arithmeticIntensity
            self.achievedTFLOPs = achievedTFLOPs
            self.bottleneck = bottleneck
            self.colorHex = colorHex
        }
    }

    /// Renders a multi-kernel log-log comparison SVG roofline plot (ideal for docs and optimization progressions).
    public static func renderMultiKernelSVG(
        ceilings: RooflineCeilings,
        precision: ComputePrecision = .fp32,
        points: [MultiKernelPlotPoint],
        progressionIndices: [Int] = [],
        title: String? = nil
    ) -> String {
        let W: Double = 920
        let H: Double = 560
        let padL: Double = 88
        let padR: Double = 44
        let padT: Double = 82
        let padB: Double = 96
        let plotW = W - padL - padR
        let plotH = H - padT - padB

        let peakDRAM = max(1.0, ceilings.peakDRAMGBs)
        let peakComp = max(0.1, ceilings.peakTFLOPs(for: precision))
        let ridge = ceilings.ridgePoint(for: precision)

        let minAI: Double = 0.04
        let maxAI: Double = 1200.0
        let minLogX = log10(minAI)
        let maxLogX = log10(maxAI)

        let minTF: Double = 0.015
        let maxTF: Double = max(peakComp * 1.5, ceilings.fp16TFLOPs * 1.35)
        let minLogY = log10(minTF)
        let maxLogY = log10(maxTF)

        func sx(_ ai: Double) -> Double {
            let v = max(minAI, min(maxAI, ai))
            return padL + ((log10(v) - minLogX) / (maxLogX - minLogX)) * plotW
        }

        func sy(_ tf: Double) -> Double {
            let v = max(minTF, min(maxTF, tf))
            return padT + plotH - ((log10(v) - minLogY) / (maxLogY - minLogY)) * plotH
        }

        func fmt(_ v: Double) -> String { String(format: "%.1f", v) }

        let startAI = max(minAI, (minTF * 1000.0) / peakDRAM)
        let p0 = (sx(startAI), sy((peakDRAM * startAI) / 1000.0))
        let pRidge = (sx(ridge), sy(peakComp))
        let pEnd = (sx(maxAI), sy(peakComp))

        var slcSVG = ""
        if let slc = ceilings.slcBandwidthGBs, slc > peakDRAM * 1.15 {
            let sStart = max(minAI, (minTF * 1000.0) / slc)
            let sRidge = (peakComp * 1000.0) / slc
            let s0 = (sx(sStart), sy((slc * sStart) / 1000.0))
            let s1 = (sx(sRidge), sy(peakComp))
            slcSVG = """
              <line x1="\(fmt(s0.0))" y1="\(fmt(s0.1))" x2="\(fmt(s1.0))" y2="\(fmt(s1.1))" stroke="#38bdf8" stroke-width="2" stroke-dasharray="6,5" opacity="0.8"/>
              <text x="\(fmt((s0.0 + s1.0) * 0.5 - 38))" y="\(fmt((s0.1 + s1.1) * 0.5 - 12))" fill="#38bdf8" font-size="11" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">SLC \(String(format: "%.0f", slc)) GB/s</text>
            """
        }

        var gridSVG = ""
        for exp in -1...3 {
            let ai = pow(10.0, Double(exp))
            guard ai >= minAI && ai <= maxAI else { continue }
            let x = sx(ai)
            let lbl = ai < 1 ? String(format: "%.1f", ai) : String(format: "%.0f", ai)
            gridSVG += """
              <line x1="\(fmt(x))" y1="\(fmt(padT))" x2="\(fmt(x))" y2="\(fmt(padT + plotH))" stroke="#1e293b" stroke-width="1"/>
              <text x="\(fmt(x))" y="\(fmt(padT + plotH + 20))" text-anchor="middle" fill="#94a3b8" font-size="11" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">\(lbl)</text>
            """
        }
        for exp in -2...1 {
            let tf = pow(10.0, Double(exp))
            guard tf >= minTF && tf <= maxTF else { continue }
            let y = sy(tf)
            let lbl = tf < 1 ? String(format: "%.2g", tf) : String(format: "%.0f", tf)
            gridSVG += """
              <line x1="\(fmt(padL))" y1="\(fmt(y))" x2="\(fmt(padL + plotW))" y2="\(fmt(y))" stroke="#1e293b" stroke-width="1"/>
              <text x="\(fmt(padL - 10))" y="\(fmt(y + 4))" text-anchor="end" fill="#94a3b8" font-size="11" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">\(lbl)</text>
            """
        }

        // Progression arrow path (e.g. gemm_naive -> gemm_tiled -> gemm_simdgroup)
        var progSVG = ""
        if progressionIndices.count >= 2 {
            for k in 0..<(progressionIndices.count - 1) {
                let a = points[progressionIndices[k]]
                let b = points[progressionIndices[k + 1]]
                progSVG += """
                  <line x1="\(fmt(sx(a.arithmeticIntensity)))" y1="\(fmt(sy(a.achievedTFLOPs)))" x2="\(fmt(sx(b.arithmeticIntensity)))" y2="\(fmt(sy(b.achievedTFLOPs)))" stroke="#fbbf24" stroke-width="1.8" stroke-dasharray="4,4" opacity="0.8" marker-end="url(#arrow)"/>
                """
            }
        }

        var pointsSVG = ""
        for (idx, pt) in points.enumerated() {
            let x = sx(pt.arithmeticIntensity)
            let y = sy(pt.achievedTFLOPs)
            let anchor = x > W - 210 ? "end" : "start"
            let dx: Double = anchor == "end" ? -11 : 11
            let dy: Double = (idx % 2 == 0) ? -8 : 16
            let lbl = escapeXML("\(pt.label) (\(String(format: "%.2f", pt.achievedTFLOPs))T)")
            pointsSVG += """
              <circle cx="\(fmt(x))" cy="\(fmt(y))" r="10" fill="\(pt.colorHex)" opacity="0.18"/>
              <circle cx="\(fmt(x))" cy="\(fmt(y))" r="5.5" fill="\(pt.colorHex)" stroke="#0f172a" stroke-width="1.5"/>
              <text x="\(fmt(x + dx))" y="\(fmt(y + dy))" text-anchor="\(anchor)" fill="#f8fafc" font-size="11.5" font-weight="600" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">\(lbl)</text>
            """
        }

        let coreLabel = ceilings.gpuCoreCount.map { "\($0)-core" } ?? ""
        let heading = escapeXML(title ?? "agxprof Empirical Roofline — \(ceilings.deviceName) (\(coreLabel))")
        let sub = escapeXML(String(format: "Measured Ceilings: %.0f GB/s DRAM | %.0f GB/s SLC | %.1f TFLOP/s %@ | Ridge %.1f FLOP/B", peakDRAM, ceilings.slcBandwidthGBs ?? 0, peakComp, precision.displayName, ridge))

        return """
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 \(Int(W)) \(Int(H))" width="\(Int(W))" height="\(Int(H))">
          <defs>
            <linearGradient id="bg" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stop-color="#0b1120"/>
              <stop offset="100%" stop-color="#0f172a"/>
            </linearGradient>
            <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
              <path d="M 0 1 L 10 5 L 0 9 z" fill="#fbbf24"/>
            </marker>
          </defs>
          <rect width="100%" height="100%" rx="12" fill="url(#bg)"/>
          <text x="\(fmt(padL))" y="36" fill="#f8fafc" font-size="19" font-weight="700" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, sans-serif">\(heading)</text>
          <text x="\(fmt(padL))" y="58" fill="#94a3b8" font-size="12" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">\(sub)</text>

        \(gridSVG)
          <rect x="\(fmt(padL))" y="\(fmt(padT))" width="\(fmt(plotW))" height="\(fmt(plotH))" fill="none" stroke="#334155" stroke-width="1.5"/>

        \(slcSVG)
          <polyline points="\(fmt(p0.0)),\(fmt(p0.1)) \(fmt(pRidge.0)),\(fmt(pRidge.1)) \(fmt(pEnd.0)),\(fmt(pEnd.1))" fill="none" stroke="#22d3ee" stroke-width="3" stroke-linejoin="round"/>
          <line x1="\(fmt(pRidge.0))" y1="\(fmt(pRidge.1))" x2="\(fmt(pRidge.0))" y2="\(fmt(padT + plotH))" stroke="#475569" stroke-width="1" stroke-dasharray="3,4"/>
          <circle cx="\(fmt(pRidge.0))" cy="\(fmt(pRidge.1))" r="4" fill="#22d3ee"/>
          <text x="\(fmt(pRidge.0 + 8))" y="\(fmt(pRidge.1 - 10))" fill="#67e8f9" font-size="11" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">Ridge \(String(format: "%.1f", ridge)) FLOP/B</text>
          <text x="\(fmt(pEnd.0 - 6))" y="\(fmt(pEnd.1 - 10))" text-anchor="end" fill="#22d3ee" font-size="11.5" font-weight="600" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">\(precision.displayName) / MMA \(String(format: "%.1f", peakComp)) TFLOP/s</text>
          <text x="\(fmt(p0.0 + 42))" y="\(fmt(p0.1 - 24))" fill="#22d3ee" font-size="11" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">DRAM \(String(format: "%.0f", peakDRAM)) GB/s</text>

        \(progSVG)
        \(pointsSVG)

          <text x="\(fmt(padL + plotW / 2))" y="\(fmt(H - 36))" text-anchor="middle" fill="#cbd5e1" font-size="13" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, sans-serif">Arithmetic Intensity (FLOP / Byte)</text>
          <text x="26" y="\(fmt(padT + plotH / 2))" text-anchor="middle" fill="#cbd5e1" font-size="13" font-family="-apple-system, BlinkMacSystemFont, Segoe UI, sans-serif" transform="rotate(-90 26 \(fmt(padT + plotH / 2)))">Achieved Performance (TFLOP/s)</text>
          <text x="\(fmt(padL))" y="\(fmt(H - 12))" fill="#64748b" font-size="10.5" font-family="ui-monospace, SFMono-Regular, Menlo, monospace">Generated directly by agxprof from empirical Apple Silicon Metal hardware timestamps</text>
        </svg>
        """
    }

    private static func escapeXML(_ text: String) -> String {
        text
            .replacingOccurrences(of: "&", with: "&amp;")
            .replacingOccurrences(of: "<", with: "&lt;")
            .replacingOccurrences(of: ">", with: "&gt;")
            .replacingOccurrences(of: "\"", with: "&quot;")
    }
}
