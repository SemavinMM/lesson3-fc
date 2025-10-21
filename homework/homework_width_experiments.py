import torch
import torch.nn as nn
import torch.optim as optim
from datasets import get_mnist_loaders
import matplotlib.pyplot as plt

# Модель с разной шириной слоев
class WidthModel(nn.Module):
    def __init__(self, layer_sizes):
        super().__init__()
        layers = []
        
        # Первый слой
        layers.append(nn.Linear(784, layer_sizes[0]))
        layers.append(nn.ReLU())
        
        # Скрытые слои
        for i in range(len(layer_sizes)-1):
            layers.append(nn.Linear(layer_sizes[i], layer_sizes[i+1]))
            layers.append(nn.ReLU())
        
        # Выходной слой
        layers.append(nn.Linear(layer_sizes[-1], 10))
        
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.net(x)

def count_parameters(model):
    #Считает количество параметров
    return sum(p.numel() for p in model.parameters())

def experiment_2_1():
    #2.1 Сравнение моделей разной ширины
    print("Эксперимент 2.1: Сравнение ширины ")
    
    train_loader, test_loader = get_mnist_loaders(batch_size=64)
    
    # Разные конфигурации ширины
    width_configs = {
        'Узкая': [64, 32, 16],
        'Средняя': [256, 128, 64], 
        'Широкая': [1024, 512, 256],
        'Очень широкая': [2048, 1024, 512]
    }
    
    results = {}
    
    for name, sizes in width_configs.items():
        print(f"\n {name} сеть: {sizes}")
        model = WidthModel(sizes)
        
        # Считаем параметры
        num_params = count_parameters(model)
        print(f"Параметров: {num_params}")
        
        # Обучаем
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = model.to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()
        
        test_accuracies = []
        
        for epoch in range(10):
            # Обучение
            model.train()
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
            
            # Тестирование
            model.eval()
            correct = 0
            total = 0
            
            with torch.no_grad():
                for images, labels in test_loader:
                    images, labels = images.to(device), labels.to(device)
                    outputs = model(images)
                    _, predicted = torch.max(outputs.data, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()
            
            test_acc = 100 * correct / total
            test_accuracies.append(test_acc)
            print(f'Эпоха {epoch+1}: Test Acc: {test_acc:.2f}%')
        
        results[name] = {
            'test_acc': test_accuracies,
            'params': num_params,
            'final_acc': test_acc
        }
    
    # Визуализация
    plt.figure(figsize=(15, 5))
    
    # Точность по эпохам
    plt.subplot(1, 3, 1)
    for name, res in results.items():
        plt.plot(res['test_acc'], label=name)
    plt.title('Точность по эпохам')
    plt.xlabel('Эпоха')
    plt.ylabel('Точность (%)')
    plt.legend()
    
    # Количество параметров
    plt.subplot(1, 3, 2)
    names = list(results.keys())
    params = [results[name]['params'] for name in names]
    plt.bar(names, params)
    plt.title('Количество параметров')
    plt.xticks(rotation=45)
    
    # Финальная точность
    plt.subplot(1, 3, 3)
    final_accs = [results[name]['final_acc'] for name in names]
    plt.bar(names, final_accs)
    plt.title('Финальная точность')
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.savefig('plots/width_comparison.png')
    plt.show()
    
    return results

def experiment_2_2():
    #2.2 Поиск оптимальной архитектуры
    print("\nЭксперимент 2.2: Поиск оптимальной архитектуры")
    
    train_loader, test_loader = get_mnist_loaders(batch_size=64)
    
    # Разные схемы изменения ширины
    patterns = {
        'Постоянная': [256, 256, 256],
        'Уменьшение': [512, 256, 128], 
        'Увеличение': [128, 256, 512],
        'Бутылочное горлышко': [512, 128, 512]
    }
    
    results = {}
    
    for name, sizes in patterns.items():
        print(f"\n--- Схема: {name} {sizes} ---")
        model = WidthModel(sizes)
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = model.to(device)
        optimizer = optim.Adam(model.parameters(), lr=0.001)
        criterion = nn.CrossEntropyLoss()
        
        # Быстрое обучение для сравнения
        for epoch in range(5):
            model.train()
            for images, labels in train_loader:
                images, labels = images.to(device), labels.to(device)
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
        
        # Финальная точность
        model.eval()
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        
        final_acc = 100 * correct / total
        results[name] = final_acc
        print(f'Финальная точность: {final_acc:.2f}%')
    
    # Визуализация
    plt.figure(figsize=(10, 6))
    names = list(results.keys())
    accuracies = list(results.values())
    
    plt.bar(names, accuracies)
    plt.title('Сравнение архитектурных схем')
    plt.ylabel('Точность (%)')
    
    # Добавляем значения на столбцы
    for i, v in enumerate(accuracies):
        plt.text(i, v + 0.5, f'{v:.1f}%', ha='center')
    
    plt.tight_layout()
    plt.savefig('plots/architecture_patterns.png')
    plt.show()
    
    return results

if __name__ == "__main__":
    import os
    os.makedirs('plots', exist_ok=True)
    
    results_2_1 = experiment_2_1()
    results_2_2 = experiment_2_2()