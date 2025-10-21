import torch
import torch.nn as nn
import torch.optim as optim
from datasets import get_mnist_loaders
import matplotlib.pyplot as plt

# Простая модель с разным количеством слоев
class SimpleModel(nn.Module):
    def __init__(self, num_layers=1):
        super().__init__()
        
        layers = []
        input_size = 784  # 28x28 пикселей
        
        # Добавляем слои
        if num_layers == 1:
            # 1 слой - линейный классификатор
            layers.append(nn.Linear(784, 10))
        
        elif num_layers == 2:
            # 2 слоя
            layers.append(nn.Linear(784, 128))
            layers.append(nn.ReLU())
            layers.append(nn.Linear(128, 10))
        
        elif num_layers == 3:
            # 3 слоя
            layers.append(nn.Linear(784, 256))
            layers.append(nn.ReLU())
            layers.append(nn.Linear(256, 128))
            layers.append(nn.ReLU())
            layers.append(nn.Linear(128, 10))
        
        elif num_layers == 5:
            # 5 слоев
            layers.append(nn.Linear(784, 512))
            layers.append(nn.ReLU())
            layers.append(nn.Linear(512, 256))
            layers.append(nn.ReLU())
            layers.append(nn.Linear(256, 128))
            layers.append(nn.ReLU())
            layers.append(nn.Linear(128, 64))
            layers.append(nn.ReLU())
            layers.append(nn.Linear(64, 10))
        
        elif num_layers == 7:
            # 7 слоев
            layers.append(nn.Linear(784, 512))
            layers.append(nn.ReLU())
            layers.append(nn.Linear(512, 512))
            layers.append(nn.ReLU())
            layers.append(nn.Linear(512, 256))
            layers.append(nn.ReLU())
            layers.append(nn.Linear(256, 256))
            layers.append(nn.ReLU())
            layers.append(nn.Linear(256, 128))
            layers.append(nn.ReLU())
            layers.append(nn.Linear(128, 64))
            layers.append(nn.ReLU())
            layers.append(nn.Linear(64, 10))
        
        self.net = nn.Sequential(*layers)
    
    def forward(self, x):
        x = x.view(x.size(0), -1)  # Преобразуем в вектор
        return self.net(x)

def train_simple_model(model, train_loader, test_loader, epochs=10):
    #Простая функция обучения
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    train_accs = []
    test_accs = []
    
    for epoch in range(epochs):
        # Обучение
        model.train()
        correct = 0
        total = 0
        
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
        
        train_acc = 100 * correct / total
        train_accs.append(train_acc)
        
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
        test_accs.append(test_acc)
        
        print(f'Эпоха {epoch+1}/{epochs}: Train Acc: {train_acc:.2f}%, Test Acc: {test_acc:.2f}%')
    
    return train_accs, test_accs

def experiment_1_1():
    #1.1 Сравнение моделей разной глубины
    print("Эксперимент 1.1: Сравнение глубины ")
    
    train_loader, test_loader = get_mnist_loaders(batch_size=64)
    
    # Модели разной глубины
    depths = [1, 2, 3, 5, 7]
    results = {}
    
    for depth in depths:
        print(f"\n--- Модель с {depth} слоями ---")
        model = SimpleModel(num_layers=depth)
        train_acc, test_acc = train_simple_model(model, train_loader, test_loader, epochs=10)
        results[depth] = {'train': train_acc, 'test': test_acc}
    
    # Визуализация
    plt.figure(figsize=(12, 5))
    
    # График точности
    plt.subplot(1, 2, 1)
    for depth, accs in results.items():
        plt.plot(accs['test'], label=f'{depth} слоев')
    plt.title('Точность на тесте')
    plt.xlabel('Эпоха')
    plt.ylabel('Точность (%)')
    plt.legend()
    
    # Финальная точность
    plt.subplot(1, 2, 2)
    final_train = [results[d]['train'][-1] for d in depths]
    final_test = [results[d]['test'][-1] for d in depths]
    
    plt.bar([d-0.2 for d in depths], final_train, width=0.4, label='Train')
    plt.bar([d+0.2 for d in depths], final_test, width=0.4, label='Test')
    plt.title('Финальная точность')
    plt.xlabel('Количество слоев')
    plt.ylabel('Точность (%)')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('plots/depth_comparison.png')
    plt.show()
    
    return results

def experiment_1_2():
    #1.2 Анализ переобучения
    print("\nЭксперимент 1.2: Анализ переобучения")
    
    train_loader, test_loader = get_mnist_loaders(batch_size=64)
    
    # Создаем модель с Dropout и BatchNorm
    class RegularizedModel(nn.Module):
        def __init__(self, use_dropout=False, use_batchnorm=False):
            super().__init__()
            layers = []
            
            layers.append(nn.Linear(784, 512))
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(512))
            layers.append(nn.ReLU())
            if use_dropout:
                layers.append(nn.Dropout(0.5))
            
            layers.append(nn.Linear(512, 256))
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(256))
            layers.append(nn.ReLU())
            if use_dropout:
                layers.append(nn.Dropout(0.5))
            
            layers.append(nn.Linear(256, 10))
            
            self.net = nn.Sequential(*layers)
        
        def forward(self, x):
            x = x.view(x.size(0), -1)
            return self.net(x)
    
    # Тестируем разные варианты
    variants = {
        'Без регуляризации': RegularizedModel(False, False),
        'Только Dropout': RegularizedModel(True, False),
        'Только BatchNorm': RegularizedModel(False, True),
        'Dropout + BatchNorm': RegularizedModel(True, True)
    }
    
    results = {}
    
    for name, model in variants.items():
        print(f"\n {name}")
        train_acc, test_acc = train_simple_model(model, train_loader, test_loader, epochs=15)
        results[name] = {'train': train_acc, 'test': test_acc}
    
    # Визуализация
    plt.figure(figsize=(15, 5))
    
    for i, (name, accs) in enumerate(results.items()):
        plt.subplot(2, 2, i+1)
        plt.plot(accs['train'], label='Train')
        plt.plot(accs['test'], label='Test')
        plt.title(name)
        plt.xlabel('Эпоха')
        plt.ylabel('Точность (%)')
        plt.legend()
    
    plt.tight_layout()
    plt.savefig('plots/overfitting_analysis.png')
    plt.show()
    
    return results

if __name__ == "__main__":
    import os
    os.makedirs('plots', exist_ok=True)
    
    results_1_1 = experiment_1_1()
    results_1_2 = experiment_1_2()