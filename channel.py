import numpy as np
import matplotlib.pyplot as plt


# ==========================================================
# Multipath Channel
# ==========================================================

def multipath_channel(signal,
                      sps):

    """
    h(t)=1δ(t)+0.5δ(t-0.3T)+0.25δ(t-0.7T)
    """

    delay1 = int(round(0.3 * sps))
    delay2 = int(round(0.7 * sps))

    h = np.zeros(delay2 + 1)

    h[0] = 1.0
    h[delay1] = 0.5
    h[delay2] = 0.25

    rx = np.convolve(
        signal,
        h,
        mode="same"
    )

    return rx, h


# ==========================================================
# Plot Channel Impulse Response
# ==========================================================

def plot_channel(h):

    plt.figure(figsize=(7,4))

    plt.stem(
        np.arange(len(h)),
        h
    )

    plt.grid(True)

    plt.xlabel("Samples")

    plt.ylabel("Amplitude")

    plt.title("Multipath Channel Impulse Response")

    plt.show()


# ==========================================================
# Carrier Frequency Offset
# ==========================================================

def carrier_frequency_offset(signal,
                             delta_f,
                             symbol_time,
                             sps):

    """
    delta_f = 0.01 / T
    """

    fs = sps / symbol_time

    t = np.arange(len(signal)) / fs

    cfo = np.exp(
        1j *
        2 *
        np.pi *
        delta_f *
        t
    )

    return signal * cfo


# ==========================================================
# Phase Offset
# ==========================================================

def phase_offset(signal,
                 phi=np.pi/6):

    return signal * np.exp(1j * phi)


# ==========================================================
# AWGN
# ==========================================================

def add_awgn(signal,
             snr_db):

    signal_power = np.mean(
        np.abs(signal)**2
    )

    snr_linear = 10**(
        snr_db/10
    )

    noise_power = (
        signal_power /
        snr_linear
    )

    noise = (

        np.sqrt(noise_power/2)

        *

        (

            np.random.randn(len(signal))

            +

            1j*np.random.randn(len(signal))

        )

    )

    return signal + noise


# ==========================================================
# Complete Channel
# ==========================================================

def channel(signal,
            sps,
            symbol_time,
            snr_db):

    ##################################################
    # Multipath
    ##################################################

    rx, h = multipath_channel(
        signal,
        sps
    )

    ##################################################
    # Frequency Offset
    ##################################################

    delta_f = 0.01 / symbol_time

    rx = carrier_frequency_offset(
        rx,
        delta_f,
        symbol_time,
        sps
    )

    ##################################################
    # Phase Offset
    ##################################################

    rx = phase_offset(
        rx,
        np.pi/6
    )

    ##################################################
    # AWGN
    ##################################################

    rx = add_awgn(
        rx,
        snr_db
    )

    return rx, h


# ==========================================================
# Plot Constellation
# ==========================================================

def plot_constellation(signal,
                       title):

    plt.figure(figsize=(6,6))

    plt.scatter(
        signal.real,
        signal.imag,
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
# Plot Real Signal
# ==========================================================

def plot_signal(signal,
                title,
                N=500):

    plt.figure(figsize=(10,4))

    plt.plot(
        signal.real[:N]
    )

    plt.grid(True)

    plt.xlabel("Sample")

    plt.ylabel("Amplitude")

    plt.title(title)

    plt.show()


# ==========================================================
# Plot Spectrum
# ==========================================================

def plot_spectrum(signal,
                  fs,
                  title):

    S = np.fft.fftshift(
        np.fft.fft(signal,4096)
    )

    f = np.linspace(
        -fs/2,
        fs/2,
        len(S)
    )

    plt.figure(figsize=(8,4))

    plt.plot(
        f,
        20*np.log10(
            np.abs(S)+1e-12
        )
    )

    plt.grid(True)

    plt.xlabel("Frequency (Hz)")

    plt.ylabel("Magnitude (dB)")

    plt.title(title)

    plt.show()
# ==========================================================
# Run Channel for Multiple SNRs
# ==========================================================

def run_channel_demo(tx_signal,
                     sps,
                     symbol_time):

    SNRs = [0, 5, 10, 15, 20, 25]

    fs = sps / symbol_time

    print("\n")
    print("=" * 70)
    print("Communication Channel Simulation")
    print("=" * 70)

    for snr in SNRs:

        print(f"\nSNR = {snr} dB")

        rx, h = channel(
            tx_signal,
            sps,
            symbol_time,
            snr
        )

        # ------------------------------------
        # Channel impulse response
        # ------------------------------------

        plot_channel(h)

        # ------------------------------------
        # Time-domain signal
        # ------------------------------------

        plot_signal(
            tx_signal,
            "Transmitted Signal"
        )

        plot_signal(
            rx,
            f"Received Signal ({snr} dB)"
        )

        # ------------------------------------
        # Spectrum
        # ------------------------------------

        plot_spectrum(
            tx_signal,
            fs,
            "Transmit Spectrum"
        )

        plot_spectrum(
            rx,
            fs,
            f"Receive Spectrum ({snr} dB)"
        )

        # ------------------------------------
        # Constellation
        # ------------------------------------

        plot_constellation(
            tx_signal[::sps],
            "Transmit Constellation"
        )

        plot_constellation(
            rx[::sps],
            f"Receive Constellation ({snr} dB)"
        )


# ==========================================================
# Channel Statistics
# ==========================================================

def channel_statistics(signal):

    print("\nSignal Statistics")

    print("----------------------------")

    print(
        "Average Power :",
        np.mean(np.abs(signal) ** 2)
    )

    print(
        "Peak Power :",
        np.max(np.abs(signal) ** 2)
    )

    print(
        "RMS :",
        np.sqrt(np.mean(np.abs(signal) ** 2))
    )

    print("----------------------------")


# ==========================================================
# Compare Input and Output
# ==========================================================

def compare_signals(tx,
                    rx):

    error = rx - tx

    mse = np.mean(
        np.abs(error) ** 2
    )

    print("\nComparison")

    print("----------------------------")

    print("MSE :", mse)

    print(
        "RMSE :",
        np.sqrt(mse)
    )

    print("----------------------------")


# ==========================================================
# Save Channel Output
# ==========================================================

def save_complex_signal(signal,
                        filename):

    data = np.column_stack([
        signal.real,
        signal.imag
    ])

    np.savetxt(
        filename,
        data,
        fmt="%.6f"
    )

    print(
        "Saved:",
        filename
    )


# ==========================================================
# Demonstration
# ==========================================================

if __name__ == "__main__":

    ######################################################
    # Example Signal
    ######################################################

    np.random.seed(1)

    sps = 8

    Tb = 1

    symbols = np.random.choice(
        [-1+1j,
         -1-1j,
         1+1j,
         1-1j],
        200
    )

    tx = np.zeros(
        len(symbols) * sps,
        dtype=complex
    )

    tx[::sps] = symbols

    ######################################################
    # Statistics
    ######################################################

    channel_statistics(tx)

    ######################################################
    # Channel Demo
    ######################################################

    run_channel_demo(
        tx,
        sps,
        Tb
    )

    ######################################################
    # One Example Output
    ######################################################

    rx, h = channel(
        tx,
        sps,
        Tb,
        20
    )

    compare_signals(
        tx,
        rx
    )

    save_complex_signal(
        rx,
        "channel_output.txt"
    )

    print("\nSimulation Finished.")