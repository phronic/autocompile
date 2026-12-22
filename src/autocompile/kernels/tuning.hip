// Only side-effect-free launches with outputs disjoint from all live inputs
// are eligible. Never replay model code or a cache update. Launch the winner
// last so subsequent operators always consume the same numerical schedule.
inline int* row_choice(int* choices, int rows) {
    return choices ? choices + (rows <= 64 ? rows - 1 : 64) : nullptr;
}

struct TimingEvents {
    hipEvent_t begin = nullptr, end = nullptr;
    ~TimingEvents() {
        if (end) hipEventDestroy(end);
        if (begin) hipEventDestroy(begin);
    }
};

template<int Count, class Launch>
inline hipError_t tune(const int (&options)[Count], int* slot, hipStream_t stream, Launch launch,
                       int count = Count, int repeats = 5) {
    if (!slot) return launch(options[0]);
    if (int chosen = __atomic_load_n(slot, __ATOMIC_RELAXED)) return launch(chosen);
    hipStreamCaptureStatus capture;
    if (auto e = hipStreamIsCapturing(stream, &capture)) return e;
    if (capture != hipStreamCaptureStatusNone) return launch(options[0]);

    TimingEvents events;
    if (auto e = hipEventCreate(&events.begin)) return e;
    if (auto e = hipEventCreate(&events.end)) return e;
    for (int i = 0; i < count; ++i) if (auto e = launch(options[i])) return e;
    // Rotate order to distribute clock ramp and queue effects. Use the median
    // of short batches, and prefer the streaming default on a near tie.
    float times[Count][5];
    for (int round = 0; round < 5; ++round) {
        for (int i = 0; i < count; ++i) {
            int j = (i + round) % count;
            if (auto e = hipEventRecord(events.begin, stream)) return e;
            for (int r = 0; r < repeats; ++r) if (auto e = launch(options[j])) return e;
            if (auto e = hipEventRecord(events.end, stream)) return e;
            if (auto e = hipEventSynchronize(events.end)) return e;
            float elapsed;
            if (auto e = hipEventElapsedTime(&elapsed, events.begin, events.end)) return e;
            int pos = round;
            while (pos && times[j][pos-1] > elapsed) {
                times[j][pos] = times[j][pos-1];
                --pos;
            }
            times[j][pos] = elapsed;
        }
    }
    int best = 0;
    for (int j = 1; j < count; ++j) if (times[j][2] < times[best][2]) best = j;
    if (times[0][2] <= times[best][2] * 1.03f) best = 0;
    // Simultaneous first calls on distinct streams may both measure. Publish
    // only a schedule ID, never a device pointer or a stream-owned object.
    int empty = 0;
    __atomic_compare_exchange_n(slot, &empty, options[best], false, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
    return launch(empty ? empty : options[best]);
}
