import cv2
import numpy as np
import matplotlib.pyplot as plt
import math

# sigma and poly_deg can be changed for each intensity!

image_path= 'grayscale.jpg'
image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

flat_image = np.resize(image, image.shape[0] * image.shape[1])
pixel_count = flat_image.shape[0]

intensity_indicies_map = {}
intensity_count_map = {}
for i in range(256):
    indicies = np.where(flat_image == i)[0]
    intensity_indicies_map[i] = indicies
    intensity_count_map[i] = indicies.shape[0]

def gaussian_distribution(pixel_count, intensity_count):
    sigma = int(pixel_count / intensity_count)
    print('sigma =', sigma)
    mean_offset = 3 * sigma # "99.7% of the values lie within 3 standard" (68–95–99.7 rule wikipedia page). mean = 0
    start, stop = -1 * mean_offset, mean_offset + 1
    x_values = np.arange(start, stop, step=1)
    distribution = np.exp(-1 * (x_values ** 2) / (2 * sigma ** 2))
    return mean_offset, distribution
# normalized_distribution = distribution #/ np.sum(distribution)

# plt.plot(x_values, normalized_distribution, label="Normal")
# plt.legend()
# plt.show()

intensity_kde_map = {}
for i in range(0, 3):
    intensity_i_kde = np.zeros(pixel_count)
    intensity_i_count = intensity_count_map[i]
    intensity_i_mean_offset, intensity_i_gaussian = gaussian_distribution(pixel_count, intensity_i_count)
    for center_j in intensity_indicies_map[i]:
        kde_start, kde_end = center_j - intensity_i_mean_offset, center_j + intensity_i_mean_offset + 1
        gaussian_start, gaussian_end = 0, intensity_i_gaussian.shape[0]
        if kde_start < 0:
            kde_start = 0
            gaussian_start = abs(center_j - intensity_i_mean_offset)
        if kde_end >  pixel_count:
            kde_end = pixel_count
            gaussian_end = abs(kde_end - kde_start)
        intensity_i_kde[kde_start:kde_end] += intensity_i_gaussian[gaussian_start:gaussian_end]
    print("Finalizing KDE for intensity", i, "-", intensity_i_count, "pixels")
    intensity_kde_map[i] = intensity_i_kde

print(pixel_count, "total pixels\n")

pixel_indices = np.arange(0, pixel_count, step=1)
for i in range(0, 3):
    plt.plot(pixel_indices, intensity_kde_map[i], label=str(i))
plt.legend(loc=1)
plt.show()

poly_deg = 5

intensity_poly_map = {}
for i in range(0, 3):
    y = intensity_kde_map[i]
    x = np.arange(0, pixel_count, step=1)
    poly_i = np.polynomial.Chebyshev.fit(x, y, poly_deg)
    print(i, '-', poly_i.coef)
    intensity_poly_map[i] = poly_i

# plt.plot(pixel_indices, intensity_kde_map[7])

for i in range(0, 3):
    intensity_fit = intensity_poly_map[i](pixel_indices)
    plt.plot(pixel_indices, intensity_fit, label=str(i))
plt.legend(loc=1)
plt.show()
