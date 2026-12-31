import AVFoundation
import Foundation

let warmup = 10
let intervals = 150
let minimum = 1.0 / 60
let maximum = 1.0 / 20

func stop(_ message: String) -> Never {
    FileHandle.standardError.write(Data("Camera timing: \(message)\n".utf8))
    exit(1)
}

final class Timing: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let ready = DispatchSemaphore(value: 0)
    var times: [(host: Double, presentation: Double)] = []
    var dropped = 0
    var wrongSize = false

    func captureOutput(_ output: AVCaptureOutput, didOutput sample: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        let host = ProcessInfo.processInfo.systemUptime
        guard times.count <= warmup + intervals else { return }
        guard let format = CMSampleBufferGetFormatDescription(sample),
              CMVideoFormatDescriptionGetDimensions(format).width == 1920,
              CMVideoFormatDescriptionGetDimensions(format).height == 1080 else {
            wrongSize = true
            ready.signal()
            return
        }
        times.append((host, CMSampleBufferGetPresentationTimeStamp(sample).seconds))
        if times.count == warmup + intervals + 1 { ready.signal() }
    }

    func captureOutput(_ output: AVCaptureOutput, didDrop sample: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        dropped += 1
    }
}

func measure(_ camera: AVCaptureDevice) throws -> Timing {
    let session = AVCaptureSession()
    let input = try AVCaptureDeviceInput(device: camera)
    guard session.canAddInput(input) else { stop("Cannot add wrist camera") }
    session.addInput(input)
    guard session.canSetSessionPreset(.hd1920x1080) else { stop("1080p unavailable") }
    session.sessionPreset = .hd1920x1080
    let output = AVCaptureVideoDataOutput()
    let queue = DispatchQueue(label: "wrist.cadence", qos: .userInteractive)
    let timing = Timing()
    output.alwaysDiscardsLateVideoFrames = true
    output.setSampleBufferDelegate(timing, queue: queue)
    guard session.canAddOutput(output) else { stop("Cannot add video output") }
    session.addOutput(output)
    session.startRunning()
    let result = timing.ready.wait(timeout: .now() + 9)
    session.stopRunning()
    queue.sync {}
    guard !timing.wrongSize else { stop("Expected native 1920 x 1080 samples") }
    guard result == .success else { stop("Timed out after \(timing.times.count) samples") }
    return timing
}

func check(_ timing: Timing) -> Bool {
    var startupFaults = 0
    var deliveryFaults = 0
    var timestampFaults = 0
    var longest = 0.0
    for index in 1..<timing.times.count {
        let previous = timing.times[index - 1]
        let current = timing.times[index]
        let host = current.host - previous.host
        let stamp = current.presentation - previous.presentation
        let late = !(minimum...maximum).contains(host)
        let irregular = !(minimum...maximum).contains(stamp)
        if index <= warmup {
            if late || irregular { startupFaults += 1 }
            continue
        }
        longest = max(longest, host)
        if late { deliveryFaults += 1 }
        if irregular { timestampFaults += 1 }
        if late || irregular {
            print(String(format: "Frame %d: host %.2f ms, presentation %.2f ms", index, host * 1000, stamp * 1000))
        }
    }
    let elapsed = timing.times[warmup + intervals].host - timing.times[warmup].host
    print("Startup: \(startupFaults)/\(warmup) irregular intervals. Reported drops (whole run): \(timing.dropped)")
    print(String(format: "%d subsequent intervals: %.2f Hz, longest delivery %.2f ms", intervals, Double(intervals) / elapsed, longest * 1000))
    print("Delivery faults: \(deliveryFaults); presentation faults: \(timestampFaults)")
    return startupFaults + deliveryFaults + timestampFaults + timing.dropped == 0
}

let devices = AVCaptureDevice.DiscoverySession(deviceTypes: [.external], mediaType: .video, position: .unspecified)
let matches = devices.devices.filter { $0.localizedName == "Innomaker-U20CAM-1080p-S1" }
guard matches.count == 1 else { stop("Expected exactly one Innomaker-U20CAM-1080p-S1; no camera opened") }
print("\(matches[0].localizedName) \(matches[0].uniqueID) | timing only, no images saved")
do {
    if !check(try measure(matches[0])) { exit(2) }
} catch {
    stop(error.localizedDescription)
}
