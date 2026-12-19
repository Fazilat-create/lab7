#include <iostream>
#include <fstream>
#include <string>
#include <cstdlib>
#include <sys/stat.h>

using namespace std;

int main(int argc, char** argv){
    if(argc != 4){
        cout << "Usage: ./bin/creator m n test|bench" << endl;
        return 1;
    }

    int m = atoi(argv[1]);
    int n = atoi(argv[2]);
    string mode = argv[3];

    if(m <= 0 || n <= 0 || (mode != "test" && mode != "bench")){
        cout << "Invalid parameters" << endl;
        return 1;
    }
    if(mode == "test" && (m < 5 || n < 5)){
        cout << "Test image must be at least 5x5" << endl;
        return 1;
    }

    mkdir("data", 0755);
    string filename = "data/image_" + to_string(m) + "x"
                      + to_string(n) + "_" + mode + ".dat";

    ofstream fout(filename);
    if(!fout){
        cout << "Cannot open file" << endl;
        return 1;
    }

    // В первой строке записываем размеры изображения.
    fout << m << " " << n << endl;

    for(int i = 0; i < m; i++){
        for(int j = 0; j < n; j++){
            int pixel;

            if(mode == "test"){
                // Освещённый квадрат 3x3 на тёмном фоне.
                pixel = 0;
                if(abs(i - m/2) <= 1 && abs(j - n/2) <= 1)
                    pixel = 1;
            } else {
                // Всё изображение освещено, кроме левого верхнего угла.
                pixel = 1;
                if(i == 0 && j == 0)
                    pixel = 0;
            }

            fout << pixel << " ";
        }
        fout << "\n";
    }

    fout.close();
    if(!fout){
        cout << "Cannot write file" << endl;
        return 1;
    }

    cout << "Written: " << filename << endl;
    return 0;
}
