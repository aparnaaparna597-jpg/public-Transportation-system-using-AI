<html><body><script>
let x=new DOMParser().parseFromString(
"<student><rollno>101</rollno><name>Arun</name><department>CSE</department><mark>85</mark></student><student><rollno>102</rollno><name>Bala</name><department>IT</department><mark>90</mark></student>","text/xml");
document.write("Student Details using DOM Parser<br>");
[...x.getElementsByTagName("student")].forEach(s=>
["rollno","name","department","mark"].forEach((t,i)=>
document.write(["Roll No","Name","Department","Mark"][i]+": "+s.getElementsByTagName(t)[0].textContent+"<br>")));
</script></body></html>
<html><body><script src="https://cdn.jsdelivr.net/npm/sax@1.4.1/lib/sax.js"></script>
<script>
let p=sax.parser(true),tag="";
document.write("Student Details using SAX Parser<br>");
p.onopentag=t=>tag=t.name;
p.ontext=t=>{
let l={rollno:"Roll No",name:"Name",department:"Department",mark:"Mark"};
if(t.trim()&&l[tag]) document.write(l[tag]+": "+t.trim()+"<br>");
};
p.write("<student><rollno>101</rollno><name>Arun</name><department>CSE</department><mark>85</mark></student><student><rollno>102</rollno><name>Bala</name><department>IT</department><mark>90</mark></student>").close();
</script></body></html>