import numpy as np
import matplotlib.pyplot as plt

# ==========================================================
# Matched Filter
# ==========================================================

def matched_filter(rx_signal, pulse):

    """
    Matched filter:
        h(t)=p*(-t)

    For real-valued pulses this is simply
    the time-reversed transmit pulse.
    """

    h = pulse[::-1]

    y = np.convolve(
        rx_signal,
        h,
        mode="same"
    )

    return y


# ==========================================================
# Symbol Timing Recovery
# ==========================================================

def symbol_sampler(filtered_signal,
                   samples_per_symbol,
                   delay=0):

    """
    Samples one symbol every SPS samples.

    delay allows changing the sampling instant
    if needed.
    """

    start = samples_per_symbol//2 + delay

    symbols = filtered_signal[
        start::samples_per_symbol
    ]

    return symbols


# ==========================================================
# Search Best Sampling Phase
# ==========================================================

def optimum_sampling(filtered_signal,
                     samples_per_symbol):

    """
    Choose the sampling phase having
    the maximum average symbol energy.
    """

    best_phase = 0
    best_energy = -1

    for phase in range(samples_per_symbol):

        s = filtered_signal[
            phase::samples_per_symbol
        ]

        energy = np.mean(
            np.abs(s)**2
        )

        if energy > best_energy:

            best_energy = energy
            best_phase = phase

    return best_phase


# ==========================================================
# Frequency Offset Estimation
# ==========================================================

def estimate_frequency(symbols):

    """
    Estimate average carrier frequency offset.

    Uses average phase difference
    between adjacent received symbols.
    """

    dphi = np.angle(

        symbols[1:] *

        np.conj(symbols[:-1])

    )

    omega = np.mean(dphi)

    return omega


# ==========================================================
# Frequency Compensation
# ==========================================================

def correct_frequency(symbols,
                      omega):

    n = np.arange(len(symbols))

    correction = np.exp(

        -1j *

        omega *

        n

    )

    return symbols * correction


# ==========================================================
# Phase Offset Estimation
# ==========================================================

def estimate_phase(symbols):

    """
    Simple phase estimator.

    Estimates the average phase
    of all received symbols.
    """

    phi = np.angle(

        np.mean(symbols)

    )

    return phi


# ==========================================================
# Phase Compensation
# ==========================================================

def correct_phase(symbols,
                  phi):

    return symbols * np.exp(-1j*phi)


# ==========================================================
# Carrier Recovery
# ==========================================================

def carrier_recovery(symbols):

    #####################################################
    # Estimate Frequency Offset
    #####################################################

    omega = estimate_frequency(symbols)

    freq_corrected = correct_frequency(

        symbols,

        omega

    )

    #####################################################
    # Estimate Phase Offset
    #####################################################

    phi = estimate_phase(

        freq_corrected

    )

    recovered = correct_phase(

        freq_corrected,

        phi

    )

    return recovered


# ==========================================================
# Constellation Plot
# ==========================================================

def plot_constellation(symbols,
                       title):

    plt.figure(figsize=(6,6))

    plt.scatter(

        symbols.real,

        symbols.imag,

        s=10,

        alpha=0.6

    )

    plt.grid(True)

    plt.axis("equal")

    plt.xlabel("In-Phase")

    plt.ylabel("Quadrature")

    plt.title(title)

    plt.show()


# ==========================================================
# Before / After Carrier Recovery
# ==========================================================

def show_recovery(before,
                  after):

    plot_constellation(

        before,

        "Before Carrier Recovery"

    )

    plot_constellation(

        after,

        "After Carrier Recovery"

    )


# ==========================================================
# Receiver Front-End
# ==========================================================

def receiver_frontend(rx_signal,
                      pulse,
                      samples_per_symbol):

    #####################################################
    # Matched Filter
    #####################################################

    filtered = matched_filter(

        rx_signal,

        pulse

    )

    #####################################################
    # Optimum Sampling
    #####################################################

    phase = optimum_sampling(

        filtered,

        samples_per_symbol

    )

    symbols = symbol_sampler(

        filtered,

        samples_per_symbol,

        phase - samples_per_symbol//2

    )

    #####################################################
    # Carrier Recovery
    #####################################################

    recovered = carrier_recovery(

        symbols

    )

    return symbols, recovered
# ==========================================================
# Euclidean Detector
# ==========================================================

def euclidean_detector(received_symbols,
                       constellation):

    """
    Minimum Euclidean Distance Detector
    """

    detected = []

    for r in received_symbols:

        distance = np.abs(
            r - constellation
        )

        index = np.argmin(distance)

        detected.append(index)

    return np.array(detected)


# ==========================================================
# Constellation Definitions
# ==========================================================

def bpsk_constellation():

    return np.array([
        -1,
         1
    ])


def qpsk_constellation():

    return np.array([

        -1-1j,

        -1+1j,

         1-1j,

         1+1j

    ]) / np.sqrt(2)


def qam16_constellation():

    level = np.array([
        -3,-1,1,3
    ])

    const = []

    for q in level[::-1]:

        for i in level:

            const.append(i+1j*q)

    const = np.array(const)

    const = const / np.sqrt(
        np.mean(np.abs(const)**2)
    )

    return const


def qam64_constellation():

    level = np.array([
        -7,-5,-3,-1,
         1, 3, 5, 7
    ])

    const = []

    for q in level[::-1]:

        for i in level:

            const.append(i+1j*q)

    const = np.array(const)

    const = const / np.sqrt(
        np.mean(np.abs(const)**2)
    )

    return const


# Gray 64-QAM
gray64_constellation = qam64_constellation


# ==========================================================
# Index to Bits
# ==========================================================

def indices_to_bits(index,
                    bits_per_symbol):

    bits = []

    for i in index:

        b = np.binary_repr(
            i,
            width=bits_per_symbol
        )

        bits.extend(

            [int(x) for x in b]

        )

    return np.array(
        bits,
        dtype=np.uint8
    )


# ==========================================================
# Receiver Detector
# ==========================================================

def detect_symbols(symbols,
                   modulation):

    modulation = modulation.upper()

    if modulation == "BPSK":

        const = bpsk_constellation()

        bps = 1

    elif modulation == "QPSK":

        const = qpsk_constellation()

        bps = 2

    elif modulation == "16QAM":

        const = qam16_constellation()

        bps = 4

    elif modulation == "64QAM":

        const = qam64_constellation()

        bps = 6

    elif modulation == "GRAY64QAM":

        const = gray64_constellation()

        bps = 6

    else:

        raise ValueError(
            "Unknown modulation."
        )

    detected_index = euclidean_detector(

        symbols,

        const

    )

    detected_bits = indices_to_bits(

        detected_index,

        bps

    )

    return detected_bits


# ==========================================================
# BER
# ==========================================================

def bit_error_rate(tx_bits,
                   rx_bits):

    N = min(

        len(tx_bits),

        len(rx_bits)

    )

    error = np.sum(

        tx_bits[:N] !=

        rx_bits[:N]

    )

    ber = error / N

    return ber


# ==========================================================
# Theoretical BER
# ==========================================================

from scipy.special import erfc


def theoretical_ber(EbN0_dB):

    EbN0 = 10**(

        EbN0_dB/10

    )

    Pb = 0.5 * erfc(

        np.sqrt(EbN0)

    )

    return Pb


# ==========================================================
# BER Table
# ==========================================================

def print_ber_table(EbN0_dB,
                    theory,
                    simulation):

    print()

    print("="*55)

    print(
        f"{'Eb/N0':<10}"
        f"{'Theory':<15}"
        f"{'Simulation'}"
    )

    print("="*55)

    for i in range(

        len(EbN0_dB)

    ):

        print(

            f"{EbN0_dB[i]:<10}"

            f"{theory[i]:<15.6e}"

            f"{simulation[i]:.6e}"

        )

    print("="*55)


# ==========================================================
# BER Plot
# ==========================================================

def plot_ber(EbN0_dB,
             theory,
             simulation,
             title):

    plt.figure(figsize=(7,5))

    plt.semilogy(

        EbN0_dB,

        theory,

        'k--',

        linewidth=2,

        label="Theory"

    )

    plt.semilogy(

        EbN0_dB,

        simulation,

        'o-',

        linewidth=2,

        label="Simulation"

    )

    plt.grid(True,
             which="both")

    plt.xlabel("Eb/N0 (dB)")

    plt.ylabel("BER")

    plt.title(title)

    plt.legend()

    plt.show()
