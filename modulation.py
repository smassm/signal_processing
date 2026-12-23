import numpy as np
import matplotlib.pyplot as plt


# ==========================================================
# Utility
# ==========================================================

def bits_to_decimal(bits):
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return value


def decimal_to_bits(value, nbits):
    return np.array(
        list(np.binary_repr(value, width=nbits)),
        dtype=int
    )


# ==========================================================
# BPSK
# ==========================================================

def bpsk_modulate(bitstream):

    symbols = np.where(bitstream == 0, -1, 1)

    return symbols.astype(complex)


def bpsk_demodulate(symbols):

    bits = (symbols.real > 0).astype(np.uint8)

    return bits


# ==========================================================
# QPSK
# ==========================================================

def qpsk_modulate(bitstream):

    if len(bitstream) % 2 != 0:
        bitstream = np.append(bitstream, 0)

    bit_pairs = bitstream.reshape(-1, 2)

    constellation = {

        (0,0): np.exp(1j*np.pi/4),
        (0,1): np.exp(1j*3*np.pi/4),
        (1,1): np.exp(1j*5*np.pi/4),
        (1,0): np.exp(1j*7*np.pi/4)

    }

    symbols = []

    for b in bit_pairs:
        symbols.append(constellation[tuple(b)])

    return np.array(symbols)


def qpsk_demodulate(symbols):

    constellation = np.array([
        np.exp(1j*np.pi/4),
        np.exp(1j*3*np.pi/4),
        np.exp(1j*5*np.pi/4),
        np.exp(1j*7*np.pi/4)
    ])

    bits = [
        [0,0],
        [0,1],
        [1,1],
        [1,0]
    ]

    out = []

    for s in symbols:

        d = np.abs(s-constellation)

        idx = np.argmin(d)

        out.extend(bits[idx])

    return np.array(out,dtype=np.uint8)


# ==========================================================
# 16QAM
# ==========================================================

levels4 = np.array([-3,-1,1,3])

const16 = []

labels16 = []

for i in range(4):

    for q in range(4):

        const16.append(levels4[i] + 1j*levels4[q])

        labels16.append(decimal_to_bits(
            i*4+q,
            4
        ))

const16 = np.array(const16)

const16 /= np.sqrt(np.mean(np.abs(const16)**2))


def qam16_modulate(bitstream):

    if len(bitstream)%4 != 0:

        pad = 4-len(bitstream)%4

        bitstream = np.append(
            bitstream,
            np.zeros(pad,dtype=int)
        )

    words = bitstream.reshape(-1,4)

    symbols = []

    for w in words:

        dec = bits_to_decimal(w)

        symbols.append(const16[dec])

    return np.array(symbols)


def qam16_demodulate(symbols):

    out=[]

    for s in symbols:

        d=np.abs(s-const16)

        idx=np.argmin(d)

        out.extend(labels16[idx])

    return np.array(out,dtype=np.uint8)


# ==========================================================
# 64QAM (Binary)
# ==========================================================

levels8=np.array([
    -7,-5,-3,-1,
    1,3,5,7
])

const64=[]

labels64=[]

for i in range(8):

    for q in range(8):

        const64.append(
            levels8[i]+1j*levels8[q]
        )

        labels64.append(
            decimal_to_bits(i*8+q,6)
        )

const64=np.array(const64)

const64/=np.sqrt(np.mean(np.abs(const64)**2))


def qam64_modulate(bitstream):

    if len(bitstream)%6!=0:

        pad=6-len(bitstream)%6

        bitstream=np.append(
            bitstream,
            np.zeros(pad,dtype=int)
        )

    words=bitstream.reshape(-1,6)

    symbols=[]

    for w in words:

        dec=bits_to_decimal(w)

        symbols.append(const64[dec])

    return np.array(symbols)


def qam64_demodulate(symbols):

    out=[]

    for s in symbols:

        d=np.abs(s-const64)

        idx=np.argmin(d)

        out.extend(labels64[idx])

    return np.array(out,dtype=np.uint8)


# ==========================================================
# Gray 64QAM
# ==========================================================

gray3 = [
    "000",
    "001",
    "011",
    "010",
    "110",
    "111",
    "101",
    "100"
]

const_gray=[]

labels_gray=[]

for i in range(8):

    for q in range(8):

        const_gray.append(
            levels8[i]+1j*levels8[q]
        )

        bits=list(gray3[i]+gray3[q])

        labels_gray.append(
            np.array(bits,dtype=int)
        )

const_gray=np.array(const_gray)

const_gray/=np.sqrt(np.mean(np.abs(const_gray)**2))


def gray64_modulate(bitstream):

    if len(bitstream)%6!=0:

        pad=6-len(bitstream)%6

        bitstream=np.append(
            bitstream,
            np.zeros(pad,dtype=int)
        )

    words=bitstream.reshape(-1,6)

    symbols=[]

    for w in words:

        for k,b in enumerate(labels_gray):

            if np.array_equal(w,b):

                symbols.append(
                    const_gray[k]
                )

                break

    return np.array(symbols)


def gray64_demodulate(symbols):

    out=[]

    for s in symbols:

        d=np.abs(s-const_gray)

        idx=np.argmin(d)

        out.extend(labels_gray[idx])

    return np.array(out,dtype=np.uint8)


# ==========================================================
# Plot constellation
# ==========================================================

def plot_constellation(
        constellation,
        labels,
        title
):

    plt.figure(figsize=(7,7))

    plt.scatter(
        constellation.real,
        constellation.imag,
        s=60
    )

    for i in range(len(constellation)):

        txt=''.join(labels[i].astype(str))

        plt.text(
            constellation.real[i]+0.05,
            constellation.imag[i]+0.05,
            txt,
            fontsize=8
        )

    plt.grid(True)

    plt.axis("equal")

    plt.xlabel("In-phase")

    plt.ylabel("Quadrature")

    plt.title(title)

    plt.show()


# ==========================================================
# Demo
# ==========================================================

if __name__=="__main__":

    plot_constellation(
        np.array([-1,1]),
        [np.array([0]),np.array([1])],
        "BPSK"
    )

    plot_constellation(
        np.array([
            np.exp(1j*np.pi/4),
            np.exp(1j*3*np.pi/4),
            np.exp(1j*5*np.pi/4),
            np.exp(1j*7*np.pi/4)
        ]),
        [
            np.array([0,0]),
            np.array([0,1]),
            np.array([1,1]),
            np.array([1,0])
        ],
        "QPSK"
    )

    plot_constellation(
        const16,
        labels16,
        "16-QAM"
    )

    plot_constellation(
        const64,
        labels64,
        "64-QAM"
    )

    plot_constellation(
        const_gray,
        labels_gray,
        "Gray 64-QAM"
    )