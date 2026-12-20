import matplotlib.pyplot as plt
import numpy as np


def five_number_summary(data: list) -> dict:
    """
    Min, Q1, Median, Q3, Max değerlerini içeren sözlük döndür.
    Output örneği: {'min': ..., 'Q1': ..., 'median': ..., 'Q3': ..., 'max': ...}
    """
    arr = np.asarray(data, dtype=float)
    if arr.size == 0:
        raise ValueError("Veri listesi boş olamaz.")

    return {
        "min": float(np.min(arr)),
        "Q1": float(np.percentile(arr, 25)),
        "median": float(np.median(arr)),
        "Q3": float(np.percentile(arr, 75)),
        "max": float(np.max(arr)),
    }


def detect_outliers(data: list) -> list:
    """
    IQR metoduyla aykırı değerleri tespit et.
    Output: [list of outliers]
    """
    arr = np.asarray(data, dtype=float)
    if arr.size == 0:
        return []

    q1 = np.percentile(arr, 25)
    q3 = np.percentile(arr, 75)
    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    return [x for x in data if x < lower_bound or x > upper_bound]


def draw_boxplot(data: list) -> None:
    """
    Verinin boxplot'unu çiz.
    Output: matplotlib görseli
    """
    arr = np.asarray(data, dtype=float)
    if arr.size == 0:
        raise ValueError("Veri listesi boş olamaz.")

    plt.figure(figsize=(8, 5))
    plt.boxplot(arr)
    plt.title("Boxplot")
    plt.ylabel("Değerler")
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.show()


def draw_histogram(data: list, title: str = "Histogram") -> None:
    """
    Histogramı çiz.
    """
    arr = np.asarray(data, dtype=float)
    if arr.size == 0:
        raise ValueError("Veri listesi boş olamaz.")

    plt.figure(figsize=(8, 5))
    plt.hist(arr, bins="auto", edgecolor="black", alpha=0.75)
    plt.title(title)
    plt.xlabel("Değerler")
    plt.ylabel("Frekans")
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.show()


# Input: [1, 2, 3, 4, 100]
# Output: skewness değeri, > 0 ise sağa çarpık
def calculate_skewness(data: list) -> float:
    """
    Veri setinin skewness (çarpıklık) değerini hesapla.
    """
    arr = np.asarray(data, dtype=float)
    if arr.size == 0:
        raise ValueError("Veri listesi boş olamaz.")

    mean = np.mean(arr)
    diff = arr - mean
    m2 = np.mean(diff ** 2)
    if m2 == 0:
        return 0.0

    m3 = np.mean(diff ** 3)
    return float(m3 / (m2 ** 1.5))


# Input: [1, 2, 3, 4, 100]
# skewness değerini hesaplamalısın. bu değere göre 'left', 'right' veya 'symmetric' değerini döndür
def is_skewed(data: list) -> str:
    """
    Skewness değerine göre 'left', 'right' veya 'symmetric' döndür.
    """
    skew = calculate_skewness(data)
    if np.isclose(skew, 0.0, atol=1e-9):
        return "symmetric"
    if skew > 0:
        return "right"
    return "left"


def calculate_covariance(x: list, y: list) -> float:
    """
    İki veri seti arasındaki kovaryansı hesapla.
    """
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.size != y_arr.size:
        raise ValueError("x ve y aynı uzunlukta olmalıdır.")
    if x_arr.size < 2:
        raise ValueError("Kovaryans hesabı için en az 2 gözlem gereklidir.")

    return float(np.cov(x_arr, y_arr, ddof=1)[0, 1])


def calculate_correlation(x: list, y: list) -> float:
    """
    Pearson correlation coefficient hesapla.
    """
    x_arr = np.asarray(x, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    if x_arr.size != y_arr.size:
        raise ValueError("x ve y aynı uzunlukta olmalıdır.")
    if x_arr.size < 2:
        raise ValueError("Korelasyon hesabı için en az 2 gözlem gereklidir.")
    if np.std(x_arr) == 0 or np.std(y_arr) == 0:
        return float("nan")

    return float(np.corrcoef(x_arr, y_arr)[0, 1])


def is_positive_correlation(x: list, y: list) -> bool:
    """
    Korelasyon pozitif mi kontrol et.
    """
    return bool(calculate_correlation(x, y) > 0)


def compare_variables(x: list, y: list) -> dict:
    """
    Hem kovaryans hem de korelasyonu döndür.
    Output: {'covariance': ..., 'correlation': ...}
    """
    return {
        "covariance": calculate_covariance(x, y),
        "correlation": calculate_correlation(x, y),
    }
