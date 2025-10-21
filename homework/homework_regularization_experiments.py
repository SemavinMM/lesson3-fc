import torch
import torch.nn as nn
import torch.optim as optim
from datasets import get_mnist_loaders
import matplotlib.pyplot as plt

# Модель для экспериментов с регуляризацией
class RegularizationModel(nn.Module):
    def __init__(self, dropout_rate=0.0, use_batchnorm=False, weight_decay=0.0):
        super().__init__()
        
        layers = []
        
        # Первый слой
        layers.append(nn.Linear(784, 512))
        if use_batchnorm:
            layers.append(nn.BatchNorm1d(512))
        layers.append(nn.ReLU())
        if dropout_rate > 0:
            layers.append(nn.Dropout(dropout_rate))
        
        # Второй слой
        layers.append(nn.Linear(512, 256))
        if use_batchnorm:
            layers.append(nn.BatchNorm1d(256))
        layers.append(nn.ReLU())
        if dropout_rate > 0:
            layers.append(nn.Dropout(dropout_rate))
        
        # Третий слой
        layers.append(nn.Linear(256, 128))
        if use_batchnorm:
            layers.append(nn.BatchNorm1d(128))
        layers.append(nn.ReLU())
        if dropout_rate > 0:
            layers.append(nn.Dropout(dropout_rate))
        
        # Выходной слой
        layers.append(nn.Linear(128, 10))
        
        self.net = nn.Sequential(*layers)
        self.weight_decay = weight_decay
    
    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.net(x)

def experiment_3_1():
    #3.1 Сравнение техник регуляризации
    print("Эксперимент 3.1: Сравнение регуляризации")
    
    train_loader, test_loader = get_mnist_loaders(batch_size=64)
    
    # Разные методы регуляризации
    methods = {
        'Без регуляризации': {'dropout_rate': 0.0, 'use_batchnorm': False, 'weight_decay': 0.0},
        'Dropout 0.1': {'dropout_rate': 0.1, 'use_batchnorm': False, 'weight_decay': 0.0},
        'Dropout 0.3': {'dropout_rate': 0.3, 'use_batchnorm': False, 'weight_decay': 0.0},
        'Dropout 0.5': {'dropout_rate': 0.5, 'use_batchnorm': False, 'weight_decay': 0.0},
        'BatchNorm': {'dropout_rate': 0.0, 'use_batchnorm': True, 'weight_decay': 0.0},
        'Dropout+BatchNorm': {'dropout_rate': 0.3, 'use_batchnorm': True, 'weight_decay': 0.0},
        'L2 регуляризация': {'dropout_rate': 0.0, 'use_batchnorm': False, 'weight_decay': 0.001}
    }
    
    results = {}
    
    for name, config in methods.items():
        print(f"\n--- {name} ---")
        model = RegularizationModel(**config)
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = model.to(device)
        
        # Используем weight decay если задан
        optimizer = optim.Adam(model.parameters(), lr=0.001, weight_decay=config['weight_decay'])
        criterion = nn.CrossEntropyLoss()
        
        train_accs = []
        test_accs = []
        
        for epoch in range(15):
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
        
        results[name] = {
            'train': train_accs,
            'test': test_accs,
            'final_train': train_accs[-1],
            'final_test': test_accs[-1],
            'gap': train_accs[-1] - test_accs[-1]  # Разрыв между train и test
        }
        
        print(f"Final - Train: {train_accs[-1]:.2f}%, Test: {test_accs[-1]:.2f}%")
        print(f"Разрыв: {results[name]['gap']:.2f}%")
    
    # Визуализация
    plt.figure(figsize=(15, 10))
    
    # Графики точности
    for i, (name, res) in enumerate(results.items()):
        plt.subplot(3, 3, i+1)
        plt.plot(res['train'], label='Train')
        plt.plot(res['test'], label='Test')
        plt.title(name)
        plt.xlabel('Эпоха')
        plt.ylabel('Точность (%)')
        plt.legend()
    
    # Сравнение финальной точности
    plt.subplot(3, 3, 8)
    names = list(results.keys())
    train_final = [results[name]['final_train'] for name in names]
    test_final = [results[name]['final_test'] for name in names]
    
    x = range(len(names))
    plt.bar([i-0.2 for i in x], train_final, width=0.4, label='Train')
    plt.bar([i+0.2 for i in x], test_final, width=0.4, label='Test')
    plt.title('Финальная точность')
    plt.xticks(x, names, rotation=45)
    plt.legend()
    
    # Разрыв между train и test
    plt.subplot(3, 3, 9)
    gaps = [results[name]['gap'] for name in names]
    plt.bar(names, gaps)
    plt.title('Разрыв Train-Test')
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    plt.savefig('plots/regularization_comparison.png')
    plt.show()
    
    return results

def experiment_3_2():
    #3.2 Простые адаптивные методы
    print("\nЭксперимент 3.2: Адаптивная регуляризация")
    
    train_loader, test_loader = get_mnist_loaders(batch_size=64)
    
    # Простая модель с разным dropout в разных слоях
    class AdaptiveModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer1 = nn.Linear(784, 512)
            self.dropout1 = nn.Dropout(0.1)  # Маленький dropout
            self.layer2 = nn.Linear(512, 256)
            self.dropout2 = nn.Dropout(0.3)  # Средний dropout
            self.layer3 = nn.Linear(256, 128)
            self.dropout3 = nn.Dropout(0.5)  # Большой dropout
            self.output = nn.Linear(128, 10)
        
        def forward(self, x):
            x = x.view(x.size(0), -1)
            x = torch.relu(self.layer1(x))
            x = self.dropout1(x)
            x = torch.relu(self.layer2(x))
            x = self.dropout2(x)
            x = torch.relu(self.layer3(x))
            x = self.dropout3(x)
            return self.output(x)
    
    print("Адаптивный Dropout")
    model = AdaptiveModel()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    train_accs = []
    test_accs = []
    
    for epoch in range(15):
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
        
        print(f'Эпоха {epoch+1}: Train: {train_acc:.2f}%, Test: {test_acc:.2f}%')
    
    # Визуализация
    plt.figure(figsize=(10, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(train_accs, label='Train')
    plt.plot(test_accs, label='Test')
    plt.title('Адаптивный Dropout')
    plt.xlabel('Эпоха')
    plt.ylabel('Точность (%)')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.bar(['Train', 'Test'], [train_accs[-1], test_accs[-1]])
    plt.title('Финальная точность')
    
    plt.tight_layout()
    plt.savefig('plots/adaptive_regularization.png')
    plt.show()
    
    return {'train': train_accs, 'test': test_accs}

if __name__ == "__main__":
    import os
    os.makedirs('plots', exist_ok=True)
    
    results_3_1 = experiment_3_1()
    results_3_2 = experiment_3_2()