def add_two_numbers():
    try:
        # Input from the user, ensuring that they enter valid integers or floats
        num1 = float(input("Enter first number (integer/float): "))
        num2 = float(input("Enter second number (integer/float): "))
        
        # Adding two numbers and storing the result in 'sum' variable.
        sum_of_numbers = num1 + num2
        
        print(f"The sum of {num1} and {num2} is: {sumin sum_of_numbers}")
    except ValueError:
        # Handling non-numeric inputs which would cause a ValueError when attempted to convert.
        print("Please enter valid integers or floats.")
        
# Call the function to execute addition operation with user input handling for edge cases and errors.
add_two_numbers()