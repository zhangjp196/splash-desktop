import Darwin

/// Samples CPU use across the whole host, including all processes and cores.
/// The result is a percentage in 0...100, not a per-process CPU percentage.
actor SystemCPUSampler {
    private struct Ticks {
        let user: UInt32
        let system: UInt32
        let idle: UInt32
        let nice: UInt32
    }

    private var previous: Ticks?

    /// Returns the utilization since the previous successful reading.
    /// The first reading and failed or zero-tick intervals return nil. A failed
    /// reading clears the baseline, so the next successful reading is also nil.
    func sample() -> Double? {
        guard let current = readTicks() else {
            previous = nil
            return nil
        }
        guard let previous else {
            self.previous = current
            return nil
        }
        self.previous = current

        // Darwin's counters are 32-bit and can wrap between readings.
        let user = UInt64(current.user &- previous.user)
        let system = UInt64(current.system &- previous.system)
        let idle = UInt64(current.idle &- previous.idle)
        let nice = UInt64(current.nice &- previous.nice)
        let busy = user + system + nice
        let total = busy + idle
        guard total > 0 else { return nil }
        return Double(busy) * 100.0 / Double(total)
    }

    private func readTicks() -> Ticks? {
        var info = host_cpu_load_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<host_cpu_load_info_data_t>.size / MemoryLayout<integer_t>.size)
        let host = mach_host_self()
        defer { mach_port_deallocate(mach_task_self_, host) }
        let result = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { infoPointer in
                host_statistics(host, HOST_CPU_LOAD_INFO, infoPointer, &count)
            }
        }
        guard result == KERN_SUCCESS,
              count >= mach_msg_type_number_t(MemoryLayout<host_cpu_load_info_data_t>.size / MemoryLayout<integer_t>.size)
        else { return nil }
        return Ticks(user: info.cpu_ticks.0, system: info.cpu_ticks.1,
                     idle: info.cpu_ticks.2, nice: info.cpu_ticks.3)
    }
}
