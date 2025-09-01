import numpy as np
import matplotlib.pyplot as plt
import math


def count_error(z_true, z_new):
    errors = []
    for i in range(len(z_true)):
        errors.append(abs(z_true[i] - z_new[i]))
    return errors


def generate_points(start=-1, end=1, num_points=100):

    step = (end - start) / (num_points - 1)
    return [start + i * step for i in range(num_points)]


def find_closest(array, value, array_used):

    if not array:
        raise ValueError("Массив не должен быть пустым")

    closest = array[0]
    min_diff = abs(array[0] - value)

    for item in array[1:]:
        if item not in array_used:
            diff = abs(item - value)
            if diff < min_diff:
                min_diff = diff
                closest = item

    return closest


def target_function(x):

    z_true = []
    for i in range(len(x)):
        z_true.append(5 * x[i] ** 4 - 3 * x[i] ** 3 - 20 * x[i] ** 2 - 10 * x[i])
    return z_true


def distribute_coordinates(coords, group_size=10):

    x = coords[::11]
    z = target_function(x)
    return x, z


def calculate_midpoints(coords):

    if len(coords) < 2:
        return []  # Если координат меньше двух, середины областей не существует.

    midpoints = []
    for i in range(len(coords) - 1):
        mid = (coords[i] + coords[i + 1]) / 2
        midpoints.append(mid)
    mid = np.append(midpoints, [])
    return mid


def idw_interpolation(x, z, xi, power=2):


    def distance(p1, p2):

        if isinstance(p1, (list, tuple)) and isinstance(p2, (list, tuple)):
            return math.sqrt(sum((a - b) ** 2 for a, b in zip(p1, p2)))
        else:
            return abs(p1 - p2)

    zi = []  # Список для хранения интерполированных значений

    for point in xi:
        numerator = 0.0
        denominator = 0.0
        exact_match = False
        exact_value = None

        for idx, train_point in enumerate(x):
            dist = distance(point, train_point)
            if dist == 0:
                exact_match = True
                exact_value = z[idx]
                break
            weight = 1 / (dist ** power)
            numerator += weight * z[idx]
            denominator += weight

        if exact_match:
            zi.append(exact_value)
        else:
            if denominator != 0:
                zi.append(numerator / denominator)
            else:
                # Если denominator равен нулю, что маловероятно,
                # можно определить поведение, например, вернуть None или среднее значение
                zi.append(None)

    return zi


def plot_initial_points(x_grid, z_true, x_selected, z_selected):

    plt.figure(figsize=(12, 6))

    # Истинная функция
    plt.plot(x_grid, z_true, label='Истинная функция', color='black', linewidth=2)

    # Обучающие точки
    plt.scatter(x_selected, z_selected, color='red', label='Обучающие точки', zorder=5)

    # Настройки графика
    plt.title('Первый график: Обучающие точки')
    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_interpolation(x_grid, z_true, x_selected, z_selected, new_x, z_new):

    plt.figure(figsize=(12, 6))

    # Истинная функция
    plt.plot(x_grid, z_true, label='Истинная функция', color='black', linewidth=2)

    # Обучающие точки
    plt.scatter(x_selected, z_selected, color='red', label='Обучающие точки', zorder=5)

    # Интерполированные новые точки
    plt.scatter(new_x, z_new, color='blue', label='Интерполированные новые точки', zorder=5)

    # Интерполированная кривая на плотной сетке
    x_dense = np.linspace(-1, 1, 1000)
    z_dense = idw_interpolation(x_selected, z_selected, x_dense, power=2)
    plt.plot(x_dense, z_dense, label='IDW Интерполяция', color='green', linestyle='--')

    # Настройки графика
    plt.title('Второй график: Интерполяция методом IDW')
    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.legend()
    plt.grid(True)
    plt.show()


def plot_errors(new_x, z_new, z_true_new):

    # Вычисляем абсолютные ошибки
    errors = count_error(z_true_new, z_new)
    # Строим график ошибок
    plt.figure(figsize=(12, 6))
    plt.bar(new_x, errors, width=0.1, color='purple', alpha=0.7, label='Абсолютная ошибка')
    plt.axhline(0, color='black', linewidth=0.8)
    plt.title('График абсолютных ошибок интерполяции методом IDW')
    plt.xlabel('x (середины отрезков)')
    plt.ylabel('Абсолютная ошибка |f_true - f_interpolated|')
    plt.legend()
    plt.grid(True, axis='y', linestyle='--', alpha=0.7)
    plt.show()


def main():
    x_grid = generate_points()
    z_true = target_function(x_grid)
    training_points = []

    x_selected, z_selected = distribute_coordinates(x_grid)
    training_points.extend(x_selected)

    new_x = calculate_midpoints(x_selected)
    training_points.extend(new_x)

    z_new = idw_interpolation(x_selected, z_selected, new_x, power=2)

    plot_initial_points(x_grid, z_true, x_selected, z_selected)

    plot_interpolation(x_grid, z_true, x_selected, z_selected, new_x, z_new)

    z_true_new = target_function(new_x)

    plot_errors(new_x, z_new, z_true_new)

    count = 100
    training_points.sort()
    z_training = target_function(training_points)
    oblasti = []
    oblasti_used = []
    while count > 0:
        errors = count_error(z_true_new, z_new)
        oblasti.extend(calculate_midpoints(training_points))
        oblasti = [x for x in oblasti]
        errors_used = []
        new_xi = []
        while 6:
            max_error = -18
            for error in errors:
                if error not in errors_used:
                    if error > max_error:
                        max_error = error
            if max_error == -18:
                break
            print(f"максимальная ошибка {max_error} в точке {new_x[errors.index(max_error)]}")
            xi = find_closest(oblasti, new_x[errors.index(max_error)], oblasti_used)
            oblasti_used.append(xi)
            errors_used.append(max_error)
            new_xi.append(xi)
        zi = idw_interpolation(training_points, z_training, new_xi)
        plot_interpolation(x_grid, z_true, training_points, z_training, new_xi, zi)
        count -= 10
        training_points.extend(new_xi)
        z_training = target_function(training_points)
        z_new = zi[:]
        z_true_new = target_function(new_xi)
        new_x = new_xi[:]


if __name__ == "__main__":
    main()
