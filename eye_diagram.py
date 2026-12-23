import numpy as np
import matplotlib.pyplot as plt


# ==========================================================
# Draw Eye Diagram
# ==========================================================

def plot_eye(signal,
             sps,
             num_traces=300,
             title="Eye Diagram"):

    plt.figure(figsize=(8,5))

    window = 2 * sps

    traces = 0

    for start in range(0,
                       len(signal)-window,
                       sps):

        segment = signal[start:start+window]

        plt.plot(
            np.arange(window)/sps,
            segment.real,
            color="blue",
            alpha=0.12
        )

        traces += 1

        if traces >= num_traces:
            break

    plt.grid(True)

    plt.xlabel("Symbol Time")

    plt.ylabel("Amplitude")

    plt.title(title)

    plt.show()


# ==========================================================
# Timing Margin
# ==========================================================

def timing_margin(signal,
                  sps):

    """
    Estimate timing margin by checking
    how wide the eye opening remains.
    """

    center = sps

    offsets = np.arange(-sps//2,
                        sps//2 + 1)

    eye = []

    for off in offsets:

        idx = np.arange(
            center + off,
            len(signal),
            sps
        )

        idx = idx[idx < len(signal)]

        sample = signal[idx].real

        if len(sample) == 0:
            eye.append(0)
            continue

        positive = sample[sample > 0]
        negative = sample[sample < 0]

        if len(positive)==0 or len(negative)==0:

            eye.append(0)

        else:

            opening = np.min(positive) - np.max(negative)

            eye.append(opening)

    eye = np.array(eye)

    best = np.argmax(eye)

    left = best

    while left > 0 and eye[left] > 0:
        left -= 1

    right = best

    while right < len(eye)-1 and eye[right] > 0:
        right += 1

    margin = right-left-1

    return margin


# ==========================================================
# Noise Margin
# ==========================================================

def noise_margin(signal,
                 sps):

    idx = np.arange(
        sps,
        len(signal),
        sps
    )

    idx = idx[idx < len(signal)]

    sample = signal[idx].real

    positive = sample[sample > 0]

    negative = sample[sample < 0]

    if len(positive)==0 or len(negative)==0:

        return 0

    upper = np.min(positive)

    lower = np.max(negative)

    return upper-lower


# ==========================================================
# Is Eye Open?
# ==========================================================

def eye_is_open(signal,
                sps):

    margin = noise_margin(signal,
                          sps)

    if margin > 0:

        return True

    return False


# ==========================================================
# Analyze One Eye
# ==========================================================

def analyze_eye(signal,
                sps,
                title=""):

    tm = timing_margin(signal,
                       sps)

    nm = noise_margin(signal,
                      sps)

    opened = eye_is_open(signal,
                         sps)

    print("="*60)

    print(title)

    print("Timing Margin :", tm, "samples")

    print("Noise Margin  :", nm)

    print("Eye Open      :", opened)

    plot_eye(signal,
             sps,
             title=title)

    return {

        "timing_margin":tm,

        "noise_margin":nm,

        "eye_open":opened

    }


# ==========================================================
# Receiver Sampling
# ==========================================================

def sample_signal(signal,
                  sps):

    idx = np.arange(
        sps,
        len(signal),
        sps
    )

    idx = idx[idx < len(signal)]

    return signal[idx]


# ==========================================================
# Print Result
# ==========================================================

def print_result(result):

    print("-----------------------------")

    print("Timing Margin :", result["timing_margin"])

    print("Noise Margin  :", result["noise_margin"])

    print("Eye Open      :", result["eye_open"])

    print("-----------------------------")

# ==========================================================
# Run All Modulations × All Pulses
# ==========================================================

from modulation import (
    bpsk_modulate,
    qpsk_modulate,
    qam16_modulate,
    qam64_modulate,
    gray64_modulate
)

from pulse_shaping import (
    rectangular_pulse,
    raised_cosine,
    root_raised_cosine,
    pulse_shape,
    matched_filter
)


def run_all_eye_diagrams():

    np.random.seed(0)

    bits = np.random.randint(
        0,
        2,
        5000
    )

    SPS = 8
    BETA = 0.35
    SPAN = 8

    pulse_dict = {

        "Rectangular":
            rectangular_pulse(SPS),

        "Raised Cosine":
            raised_cosine(
                beta=BETA,
                span=SPAN,
                sps=SPS
            ),

        "Root Raised Cosine":
            root_raised_cosine(
                beta=BETA,
                span=SPAN,
                sps=SPS
            )
    }

    modulation_dict = {

        "BPSK":
            bpsk_modulate(bits),

        "QPSK":
            qpsk_modulate(bits),

        "16QAM":
            qam16_modulate(bits),

        "64QAM":
            qam64_modulate(bits),

        "Gray64QAM":
            gray64_modulate(bits)

    }

    results = []

    print("\n")
    print("="*90)
    print(
        f"{'Modulation':<18}"
        f"{'Pulse':<22}"
        f"{'Eye':<10}"
        f"{'Timing':<12}"
        f"{'Noise'}"
    )
    print("="*90)

    for mod_name, symbols in modulation_dict.items():

        for pulse_name, pulse in pulse_dict.items():

            tx = pulse_shape(
                symbols,
                pulse,
                SPS
            )

            rx = matched_filter(
                tx,
                pulse
            )

            result = analyze_eye(
                rx,
                SPS,
                title=f"{mod_name} + {pulse_name}"
            )

            results.append([

                mod_name,

                pulse_name,

                result["eye_open"],

                result["timing_margin"],

                result["noise_margin"]

            ])

            print(
                f"{mod_name:<18}"
                f"{pulse_name:<22}"
                f"{str(result['eye_open']):<10}"
                f"{result['timing_margin']:<12}"
                f"{result['noise_margin']:.4f}"
            )

    print("="*90)

    return results


# ==========================================================
# Best Combination Finder
# ==========================================================

def best_combination(results):

    best = max(
        results,
        key=lambda x: x[4]
    )

    print("\nBest Eye Opening\n")

    print("Modulation :", best[0])

    print("Pulse      :", best[1])

    print("Noise Margin :", best[4])

    print("Timing Margin :", best[3])


# ==========================================================
# Worst Combination Finder
# ==========================================================

def worst_combination(results):

    worst = min(
        results,
        key=lambda x: x[4]
    )

    print("\nWorst Eye Opening\n")

    print("Modulation :", worst[0])

    print("Pulse      :", worst[1])

    print("Noise Margin :", worst[4])

    print("Timing Margin :", worst[3])


# ==========================================================
# Save Result Table
# ==========================================================

def save_results(results,
                 filename="eye_results.txt"):

    with open(filename,"w") as f:

        f.write(
            "Modulation\tPulse\tEyeOpen\tTimingMargin\tNoiseMargin\n"
        )

        for r in results:

            f.write(

                f"{r[0]}\t"

                f"{r[1]}\t"

                f"{r[2]}\t"

                f"{r[3]}\t"

                f"{r[4]:.6f}\n"

            )

    print("\nResults saved to",filename)


# ==========================================================
# Main
# ==========================================================

if __name__ == "__main__":

    results = run_all_eye_diagrams()

    best_combination(results)

    worst_combination(results)

    save_results(results)