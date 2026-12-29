from pydantic import BaseModel, EmailStr, Field
from typing import Optional

class student(BaseModel):

    name: str = 'sibtain'
    age: Optional[int] = None
    email: EmailStr
    cgpa: float = Field(gt=0, lt=4, default=2.5)

new_student = {'age': 19, 'cgpa':3.83}

stu = student(**new_student)

student_dict = dict(student)

print(student_dict['age'])

student_json = student.model_dump_json() 