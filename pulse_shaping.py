import numpy as np
import matplotlib.pyplot as plt


# ==========================================================
# Rectangular Pulse
# ==========================================================

def rectangular_pulse(sps):

    return np.ones(sps)


# ==========================================================
# Raised Cosine Pulse
# ==========================================================

def raised_cosine(beta=0.35,
                  span=8,
                  sps=8):

    t = np.arange(
        -span/2,
        span/2 + 1/sps,
        1/sps
    )

    h = np.zeros(len(t))

    for i, x in enumerate(t):

        if abs(x) < 1e-10:

            h[i] = 1

        elif beta != 0 and abs(abs(2*beta*x)-1) < 1e-10:

            h[i] = np.pi/4 * np.sinc(1/(2*beta))

        else:

            h[i] = (
                np.sinc(x)
                *
                np.cos(np.pi*beta*x)
                /
                (1-(2*beta*x)**2)
            )

    h = h / np.sqrt(np.sum(h**2))

    return h


# ==========================================================
# Root Raised Cosine Pulse
# ==========================================================

def root_raised_cosine(beta=0.35,
                       span=8,
                       sps=8):

    t = np.arange(
        -span/2,
        span/2 + 1/sps,
        1/sps
    )

    h = np.zeros(len(t))

    for i, x in enumerate(t):

        if abs(x) < 1e-10:

            h[i] = (
                1
                - beta
                + 4*beta/np.pi
            )

        elif abs(abs(4*beta*x)-1) < 1e-10:

            h[i] = (
                beta/np.sqrt(2)
            ) * (
                (1+2/np.pi)
                *
                np.sin(np.pi/(4*beta))
                +
                (1-2/np.pi)
                *
                np.cos(np.pi/(4*beta))
            )

        else:

            numerator = (
                np.sin(np.pi*x*(1-beta))
                +
                4*beta*x
                *
                np.cos(np.pi*x*(1+beta))
            )

            denominator = (
                np.pi*x
                *
                (
                    1-(4*beta*x)**2
                )
            )

            h[i] = numerator / denominator

    h = h / np.sqrt(np.sum(h**2))

    return h


# ==========================================================
# Upsample Symbols
# ==========================================================

def upsample(symbols,
             sps):

    x = np.zeros(
        len(symbols)*sps,
        dtype=complex
    )

    x[::sps] = symbols

    return x


# ==========================================================
# Pulse Shaping
# ==========================================================

def pulse_shape(symbols,
                pulse,
                sps):

    up = upsample(symbols, sps)

    shaped = np.convolve(
        up,
        pulse,
        mode='same'
    )

    return shaped


# ==========================================================
# Matched Filter
# ==========================================================

def matched_filter(rx,
                   pulse):

    h = pulse[::-1].conj()

    return np.convolve(
        rx,
        h,
        mode='same'
    )


# ==========================================================
# Frequency Response
# ==========================================================

def plot_frequency_response(
        pulse,
        sps,
        title):

    H = np.fft.fftshift(
        np.fft.fft(pulse,4096)
    )

    f = np.linspace(
        -0.5,
        0.5,
        len(H)
    ) * sps

    plt.figure(figsize=(8,4))

    plt.plot(
        f,
        20*np.log10(
            np.abs(H)+1e-12
        )
    )

    plt.grid(True)

    plt.xlabel("Normalized Frequency")

    plt.ylabel("Magnitude (dB)")

    plt.title(title)

    plt.show()


# ==========================================================
# Plot Pulse
# ==========================================================

def plot_pulse(
        pulse,
        sps,
        title):

    t = np.arange(len(pulse))/sps

    plt.figure(figsize=(8,4))

    plt.plot(t,pulse)

    plt.grid(True)

    plt.xlabel("Time (Symbols)")

    plt.ylabel("Amplitude")

    plt.title(title)

    plt.show()


# ==========================================================
# Demo
# ==========================================================

if __name__ == "__main__":

    SPS = 8
    BETA = 0.35
    SPAN = 8

    rect = rectangular_pulse(SPS)

    rc = raised_cosine(
        beta=BETA,
        span=SPAN,
        sps=SPS
    )

    rrc = root_raised_cosine(
        beta=BETA,
        span=SPAN,
        sps=SPS
    )

    plot_pulse(
        rect,
        SPS,
        "Rectangular Pulse"
    )

    plot_pulse(
        rc,
        SPS,
        "Raised Cosine"
    )

    plot_pulse(
        rrc,
        SPS,
        "Root Raised Cosine"
    )

    plot_frequency_response(
        rect,
        SPS,
        "Rectangular Spectrum"
    )

    plot_frequency_response(
        rc,
        SPS,
        "Raised Cosine Spectrum"
    )

    plot_frequency_response(
        rrc,
        SPS,
        "Root Raised Cosine Spectrum"
    )

    print("Rectangular pulse length :", len(rect))
    print("Raised Cosine length     :", len(rc))
    print("Root RC length           :", len(rrc))