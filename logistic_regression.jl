#!/usr/bin/env julia
"""
Regresión logística con regularización L2 implementada manualmente.
Requiere: CSV, DataFrames, LinearAlgebra, Statistics
"""

using CSV, DataFrames, LinearAlgebra, Statistics

# Función sigmoide
sigmoid(z) = 1.0 ./ (1.0 .+ exp.(-z))

# Función de coste y gradiente (regularizada)
function cost_gradient(X, y, θ, λ)
    m = length(y)
    h = sigmoid(X * θ)
    # Coste
    J = (1/m) * (-y' * log.(h) - (1 .- y)' * log.(1 .- h)) +
        (λ/(2m)) * (θ[2:end]' * θ[2:end])
    # Gradiente
    grad = (1/m) * X' * (h - y) + (λ/m) * θ
    grad[1] = (1/m) * X[:,1]' * (h - y)   # sin regularizar el intercepto
    return J, grad
end

# Entrenamiento con gradiente descendente por lotes
function train_logistic_regression(X, y; λ=0.0001, η=0.3, max_iter=3000)
    # Añadir columna de unos para el intercepto
    X_aug = hcat(ones(size(X,1)), X)
    θ = zeros(size(X_aug,2))
    for _ in 1:max_iter
        J, grad = cost_gradient(X_aug, y, θ, λ)
        θ -= η * grad
    end
    return θ
end

# Predicción de probabilidades
function predict_proba(X, θ)
    X_aug = hcat(ones(size(X,1)), X)
    return sigmoid(X_aug * θ)
end

# Predicción de clase (umbral 0.5)
predict_class(proba) = proba .>= 0.5

function main()
    # Cargar datos
    X_train = Matrix(CSV.read("X_train.csv", DataFrame))
    X_test  = Matrix(CSV.read("X_test.csv", DataFrame))
    y_train = CSV.read("y_train.csv", DataFrame)[!, 1]   # vector
    y_test  = CSV.read("y_test.csv", DataFrame)[!, 1]    # vector

    # Estandarizar (usando media y std del entrenamiento)
    μ = mean(X_train, dims=1)
    σ = std(X_train, dims=1)
    X_train_scaled = (X_train .- μ) ./ σ
    X_test_scaled  = (X_test  .- μ) ./ σ

    # Entrenar
    θ = train_logistic_regression(X_train_scaled, y_train; λ=0.0001, η=0.3, max_iter=3000)

    # Evaluar
    train_pred = predict_class(predict_proba(X_train_scaled, θ))
    test_pred  = predict_class(predict_proba(X_test_scaled, θ))

    train_acc = mean(y_train .== train_pred)
    test_acc  = mean(y_test  .== test_pred)

    println("Train score: ", round(train_acc, digits=4))
    println("Test score:  ", round(test_acc, digits=4))
end

main()