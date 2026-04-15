def add_two_numbers(num1, num2):
    # Check if the inputs are numeric values (either integers or floats)
    try:
        num1 = float(num1)
        num2 = float(num2)
    except ValueError:  # This exception is raised when casting to a float fails.
        print("Both inputs must be numbers.")
        return None
    
    # Attempt addition, handling the case where non-numeric values were provided earlier.
    try:
        result = num1 + num2
        return result  # Returning the sum of two numbers safely and cleanly handled any conversion issues from string inputs to floats which might raise a ValueError exception if not numeric strings are used as input parameters. This ensures that our function is robust against various forms of user error, making it more reliable for usage in different scenarios where users may provide data inconsistently formatted.
    except Exception as e:  # Generic exception handling to catch any unforeseen errors during the addition operation itself (although unlikely).
        print(f"An unexpected error occurred: {e}")
        return None

# Example usage of add_two_numbers function with user inputs gathered through input() method. The try-except block is used here for handling non-numeric string entries that might be provided by the user, ensuring a robust and clean execution flow without terminating unexpectedly due to invalid input data types. 
if __name__ == "__main__":
    num1 = input("Enter first number: ")  # Gathering inputs from the user as strings for flexibility in handling different numeric formats (e.g., integers, decimals).
    num2 = input("Enter second number: ")
    
    sum_result = add_two_numbers(num1, num2)
    if sum_result is not None:  # Verifying that a result was returned before attempting to print it. This safeguards against situations where the function might have been called without proper inputs or in case of an internal error during execution (which would return `None`).
        print(f"The sum is {sum_result}")