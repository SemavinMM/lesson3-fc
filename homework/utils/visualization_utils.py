import matplotlib.pyplot as plt
import numpy as np

def plot_comparison_bar(results_dict, title, xlabel, ylabel, rotation=45):
    # столбчатая диаграмма для сравнения результатов"""
    plt.figure(figsize=(10, 6))
    names = list(results_dict.keys())
    values = list(results_dict.values())
    
    plt.bar(names, values)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.xticks(rotation=rotation)

    for i, v in enumerate(values):
        plt.text(i, v + 0.01 * max(values), f'{v:.3f}', ha='center')
    
    plt.tight_layout()
    plt.show()

def plot_learning_curves(train_history, test_history, title):

    plt.figure(figsize=(10, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_history, label='Train')
    plt.plot(test_history, label='Test')
    plt.title(f'{title} - Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    
    plt.tight_layout()
    plt.show()